"""Offline M2 integration, including real archive verification with an editable hero."""
from hashlib import sha256
from io import BytesIO
import shutil
import socket

import numpy as np
from PIL import Image
import pytest
import trimesh as tm

from scenon.adapters import hero_providers as hp
from scenon.core.glb import append_bytes, array, embedded_image, encode_glb, load_glb
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.create import assets
from scenon.create.assets import BUNDLED, CLOUD, FALLBACK, LOCAL, procedural_plan, resolve_asset_plan
from scenon.create.bind import lift_binding
from scenon.create.compile import (_plan_walk_route, build_delivery_settings, check_walk_corridor, compile_spec)
from scenon.create.frame import evaluation_partition
from scenon.create.refine import refine_scene
from scenon.create.refine_gates import (_depth_metrics, _locked_and_relations, diagnose, exposure_record)
from scenon.creation.hero import MATERIAL_VERSION, fit_asset
from scenon.creation.observe import Capture
from scenon.delivery.build import deliver
from scenon.delivery.textures import texture_manifest
from scenon.style.color import hex_to_linear_rgb, linear_albedo_mean, linear_rgb_to_oklab
from scenon.tests.test_create import _make_synthetic_capture
from scenon.tests.test_genshin_delivery import _require_godot


INDEX = read(BUNDLED/"index.json")["assets"]
CHAIR = next(o for o in INDEX if o["class"] == "chair")


def test_color_targets_rank_numeric_strings_and_skip_malformed_dimensions():
    from scenon.create.assets import _color_targets

    wood = dict(op="box", family="wood", color="#abcdef", size=["0.5", "1", "0.6"])
    parts = [dict(wood, color="#111111", size=[.2, .2, .2]), wood]
    parts.extend(dict(wood, color="#222222", size=size)
                 for size in (None, [2, "bad", 2], [2, 2], [2, "inf", 2], [[2, 2, 2]]))
    assert _color_targets(dict(uid="Box"), parts) == {"wood": "#abcdef"}


@pytest.mark.parametrize("row", INDEX, ids=lambda o:o["id"])
def test_bundled_integrity(row):
    path = BUNDLED/row["file"]
    raw = path.read_bytes()
    assert sha256(raw).hexdigest() == row["sha256"]
    assert (row["styles"], row["up"], row["front"]) == (["genshin"], "+Y", "-Z")
    doc, binary = load_glb(path)
    meta = doc["asset"]["extras"]["creation"]
    assert meta["texture_manifest"]["version"] == MATERIAL_VERSION
    assert len(texture_manifest(path, meta)) > 1
    assert all(m.get("alphaMode", "OPAQUE") in ("OPAQUE", "MASK") for m in doc["materials"])
    assert all(i["mimeType"] == "image/png" and "bufferView" in i for i in doc["images"])
    parts = [m["primitives"][0]["attributes"] for m in doc["meshes"]]
    assert all({"POSITION","TANGENT","TEXCOORD_0"} <= p.keys() for p in parts)
    points = np.vstack([array(doc,binary,p["POSITION"]) for p in parts])+doc["nodes"][0]["translation"]
    np.testing.assert_allclose(np.ptp(points, axis=0), row["span_xyz"], atol=1e-7)
    np.testing.assert_allclose(points.min(0), np.array(row["span_xyz"])*[-.5,0,-.5], atol=1e-7)
    assert fit_asset(raw,row["span_xyz"],entry=row)["uniform_scale"] == pytest.approx(1.)
    triangles = []
    for mesh in doc["meshes"]:
        for prim in mesh["primitives"]:
            vertices = array(doc, binary, prim["attributes"]["POSITION"])
            indices = array(doc, binary, prim["indices"]).reshape(-1, 3)
            triangles.extend(tuple(sorted(map(tuple, tri))) for tri in vertices[indices])
    assert len(set(triangles)) == len(triangles)
    if row["class"] == "lamp":
        assert any("emissiveFactor" in m for m in doc["materials"])


@pytest.mark.parametrize("asset_id,kind,span", [
    ("sideboard_low_01", "cabinet", [1.4, .58, .44]),
    ("sofa_compact_01", "sofa", [1.45, .84, .86]),
    ("side_table_rect_01", "side_table", [.55, .54, .45]),
])
def test_bundled_furniture_proportions(asset_id, kind, span):
    row = next(o for o in INDEX if o["id"] == asset_id)
    assert row["class"] == kind
    np.testing.assert_allclose(row["span_xyz"], span, atol=.01)


def _box(uid, at, size):
    return dict(uid=uid, at=at, parts=[dict(op="box", size=size, at=[0,size[1]/2,0], family="wood")])


@pytest.fixture
def room(tmp_path):
    size = CHAIR["span_xyz"]
    chair = _box("DiningChair", [1,0,0], size)
    chair.update(yaw=33, shadow=False)
    chair["parts"].append(dict(op="box",family="fabric",at=[0,.5,0],size=[.43,.06,.39]))
    spec = dict(groups=[_box("Floor",[0,-.18,0],[5,.18,5]), chair])
    obj = dict(uid="DiningChair", role="editable", origin="observed", evidence=["f000"],
               lifted_anchors=[dict(frame=0, pixel=[100,75])], span_xyz=size)
    binding = dict(style="genshin", intent="Keep the chair editable", objects=[obj], relations=[],
                   walk_task=dict(start_xz=[-.55,1.5], end_xz=[-.55,-1.5]),
                   mood=dict(palette_hex=["#ffd494","#6c928d"]))
    obs = dict(floor_bounds=[-2.5,2.5,-2.5,2.5], ceiling_y=2.7,
               key_views=[dict(frame=1,eye=[0,1.4,2],at=[.8,.6,0],up=[0,1,0],fov=62)])
    return spec, binding, obs


def _resolve(room, work, **options):
    spec, binding, obs = room
    ref = compile_spec(spec, work/"reference", binding, "genshin", asset_plan=procedural_plan(binding))
    return resolve_asset_plan(spec, ref, obs, binding, work, **options)


def _compile(room, work, plan):
    spec, binding, _ = room
    return compile_spec(spec, work, binding, "genshin", asset_plan=plan)


@pytest.mark.parametrize("asset_id,target", [
    ("sofa_compact_01", "#b9aa97"), ("sofa_plush_01", "#bcac9c"), ("dining_chair_01", "#21120d"),
])
def test_per_uid_hero_colors_preserve_accents_and_data_maps(room, tmp_path, asset_id, target):
    spec, binding, _ = room
    entry = next(o for o in INDEX if o["id"] == asset_id)
    path = BUNDLED / entry["file"]
    src, binary = load_glb(path)
    uid = "DiningChair" if entry == CHAIR else "Sofa"
    spec["groups"][1] = _box(uid, [1, 0, 0], entry["span_xyz"])
    binding["objects"][0].update(uid=uid, measured_color=target, material="wood" if entry == CHAIR else "fabric")
    plan = _resolve(room, tmp_path)
    assert plan.data["harmonization_version"] == 3 and plan.data["assets"][uid]["asset_id"] == asset_id
    doc, data = load_glb(_compile(room, tmp_path, plan) / "world.glb")

    def texture(doc, data, info):
        return embedded_image(doc, data, doc["textures"][info["index"]]["source"])

    mats = [m for m in doc["materials"] if m["name"].startswith(uid + "_")]
    colors = {}
    for i, (old, new) in enumerate(zip(src["materials"], mats, strict=True)):
        p, q = (m["pbrMetallicRoughness"] for m in (old, new))
        for first, last in [(old["normalTexture"], new["normalTexture"]),
                            (p["metallicRoughnessTexture"], q["metallicRoughnessTexture"])]:
            assert texture(src, binary, first) == texture(doc, data, last)
        mean = linear_albedo_mean(Image.open(BytesIO(texture(doc, data, q["baseColorTexture"]))))
        a, b = (linear_rgb_to_oklab(mean * m["baseColorFactor"][:3]) for m in (p, q))
        colors[i] = b
        if i == 4 or (entry == CHAIR and i == 0):
            goal = linear_rgb_to_oklab(hex_to_linear_rgb(target))
            assert np.linalg.norm(b-goal) < .06 * np.linalg.norm(a-goal)
        elif entry == CHAIR and i in (1, 2, 3):
            goal = linear_rgb_to_oklab(hex_to_linear_rgb(target))
            assert np.linalg.norm(b-goal) < .1 * np.linalg.norm(a-goal)
        else:
            assert p["baseColorFactor"] == q["baseColorFactor"]
    if entry == CHAIR:
        for i in (2, 3):
            assert 0 < colors[i][0] - colors[0][0] < .035
        assert colors[1][0] < colors[0][0] < .25
        assert colors[5][0] > colors[4][0] + .3
    assert sha256(path.read_bytes()).hexdigest() == entry["sha256"]


def test_library_order_digest_actual_bounds_and_offline_fallback(room, tmp_path):
    lib = tmp_path/"lib"
    lib.mkdir()
    shutil.copy(BUNDLED/CHAIR["file"],lib)
    entries = [dict(CHAIR,id="zz"),dict(CHAIR,id="aa"),dict(CHAIR,id="a2",sha256="0"*64),
               dict(CHAIR,id="a1",span_xyz=(np.array(CHAIR["span_xyz"])*2).tolist())]
    write(lib/"index.json",dict(version=1,assets=entries))
    plan = _resolve(room,tmp_path,hero_library=lib)
    row = plan.data["assets"]["DiningChair"]
    assert row["route"] == LOCAL and row["asset_id"] == "aa"
    assert "digest" in row["fallback_reason"] and "bounds" in row["fallback_reason"]
    assert read(tmp_path/"asset_plan.json") == plan.data
    scene_dir = _compile(room,tmp_path,plan)
    chair = Scene.load(scene_dir).instances["DiningChair"]
    assert chair.collision and not chair.shadow and chair.options["evidence"] == ["f000"]
    assert chair.transform[0,0] == pytest.approx(np.cos(np.deg2rad(33)))
    assert np.allclose(np.ptp(chair.world_mesh().apply_transform(np.linalg.inv(chair.transform)).vertices,0),
                       CHAIR["span_xyz"])
    assert all(p.material["projection"] == "imported" for p in chair.parts.values())
    # A pin outlives any mutation of the library, but a new resolution must recheck the file.
    before = (scene_dir/"world.glb").read_bytes()
    (lib/CHAIR["file"]).unlink()
    assert (_compile(room,tmp_path,plan)/"world.glb").read_bytes() == before
    for path in (lib, tmp_path/"missing"):
        offline = _resolve(room,tmp_path,hero_library=path,resume=True)
        assert offline.data["assets"]["DiningChair"]["route"] == FALLBACK
        assert plan.digest != offline.digest
        assert len(Scene.load(_compile(room,tmp_path,offline)).instances["DiningChair"].parts) == 2


@pytest.mark.parametrize("sampler", [{"wrapS": 33071}, {"wrapT": 33648}, {"wrapS": 10497}, {}])
def test_hero_sampler_resolution(room, tmp_path, sampler):
    lib = tmp_path / "library"
    lib.mkdir()
    doc, binary = load_glb(BUNDLED / CHAIR["file"])
    doc["samplers"] = [{}, sampler]
    texture = doc["materials"][-1]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    doc["textures"][texture]["sampler"] = 1
    data = encode_glb(doc, binary)
    (lib / "chair.glb").write_bytes(data)
    entry = dict(CHAIR, file="chair.glb", sha256=sha256(data).hexdigest())
    write(lib / "index.json", dict(version=1, assets=[entry]))
    plan = _resolve(room, tmp_path, hero_library=lib)
    row = plan.data["assets"]["DiningChair"]
    if 33071 in sampler.values() or 33648 in sampler.values():
        assert row["route"] == FALLBACK and "wrap" in row["fallback_reason"]
        assert not plan.sources
    else:
        assert row["route"] == LOCAL


@pytest.mark.parametrize("defect", ["aspect", "reflected", "nonfinite", "front", "collapsed"])
def test_strict_fit_guard(defect):
    raw = (BUNDLED/CHAIR["file"]).read_bytes()
    target = np.array(CHAIR["span_xyz"])
    doc, binary = load_glb(raw)
    if defect == "aspect":
        target[0] *= 2
    elif defect == "front":
        doc["asset"]["extras"]["front"] = "-Y"
    elif defect == "nonfinite":
        attr = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        offset = doc["bufferViews"][doc["accessors"][attr]["bufferView"]]["byteOffset"]
        binary[offset:offset+4] = np.float32(np.nan).tobytes()
    else:
        doc["nodes"][1]["scale"] = [-1 if defect=="reflected" else 0,1,1]
    with pytest.raises(ValueError):
        fit_asset(encode_glb(doc,binary),target)


class Provider:
    provider_id = "offline"
    model_version = "1"

    def __init__(self, output):
        self.output = output
        self.calls = []

    def concept(self, crop_png, *, brief, seed):
        assert "chair" in brief and Image.open(BytesIO(crop_png)).width < 160
        self.calls.append("concept")
        return crop_png

    def image_to_3d(self, sheet_png, *, seed):
        self.calls.append("3d")
        return self.output


def test_cloud_cache_replay_and_fallback(room,tmp_path,monkeypatch):
    monkeypatch.setattr(socket,"socket",lambda *a,**kw:pytest.fail("Network access"))
    room[2]["capture_dir"] = str(_make_synthetic_capture(tmp_path/"cap"))
    raw = (BUNDLED/CHAIR["file"]).read_bytes()
    provider = Provider(raw)
    uid = "DiningChair"
    work = tmp_path/"work"
    opts = dict(hero_provider=provider,cloud_uids=[uid])
    assert _resolve(room,work,hero_provider=provider).data["assets"][uid]["route"] == LOCAL
    assert not provider.calls
    first = _resolve(room, work, **opts)
    row = first.data["assets"][uid]
    assert row["route"] == CLOUD and row["provider_crop_frames"] == [0]
    original = (_compile(room,work,first)/"world.glb").read_bytes()
    for options in (opts, dict(resume=True)):
        repeat = _resolve(room,work,**options)
        assert repeat.digest == first.digest
        assert (_compile(room,work,repeat)/"world.glb").read_bytes() == original
    assert provider.calls == ["concept","3d"]
    (work/"hero_cache"/row["source_sha256"]).write_bytes(b"bad")
    fallback = _resolve(room,work,resume=True)
    assert fallback.data["assets"][uid]["route"] == LOCAL and fallback.data["provider_crop_frames"] == [0]
    assert fallback.digest != first.digest
    provider.output = b"broken"
    failure = _resolve(room,tmp_path/"bad", **opts)
    assert failure.data["assets"][uid]["route"] == LOCAL and failure.data["provider_crop_frames"] == [0]
    assert not (tmp_path/"bad/hero_cache/requests").exists()


@pytest.fixture
def cloud_request(tmp_path, monkeypatch):
    crop = BytesIO()
    Image.new("RGB", (32, 32)).save(crop, "PNG")
    monkeypatch.setattr(assets, "_crop", lambda *args: crop.getvalue())

    def generate(provider, pin=None):
        return assets._cloud(tmp_path, {}, "chair", {}, provider, set(), pin, "genshin")

    return generate


@pytest.mark.parametrize("extras, expected", [(None, "+X"), ({"front": "+Z"}, "+Z"),
                                              ({"up": "+Y", "front": "-Z"}, "-Z")])
def test_tripo_front_fallback(cloud_request, extras, expected):
    doc, binary = load_glb((BUNDLED / CHAIR["file"]).read_bytes())
    doc["asset"] = dict(version="2.0")
    if extras is not None:
        doc["asset"]["extras"] = extras
    provider = hp.TripoHeroProvider(api_key="offline")
    provider.image_to_3d = Provider(encode_glb(doc, binary)).image_to_3d
    clean, _, _ = cloud_request(provider)
    assert load_glb(clean)[0]["asset"]["extras"]["front"] == expected


def test_focal_crop_fits_provider_limits_before_taking_slot(room, tmp_path, monkeypatch):
    spec, binding, obs = room
    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=1)
    obs["capture_dir"] = str(cap)
    meta = read(cap / "transforms.json")
    frame = meta["frames"][0]
    frame.update(w=6000, h=600, cx=3000, cy=300, fl_x=4000, fl_y=4000)
    write(cap / "transforms.json", meta)
    Image.new("RGB", (6000, 600), "red").save(cap / frame["file_path"])
    Image.new("I;16", (6000, 600), 1000).save(cap / frame["depth_file_path"])
    obj = binding["objects"][0]
    large = dict(obj, uid="Large", lifted_anchors=[dict(frame=0, pixel=[3000, 300])], span_xyz=[2, 2, 2])
    binding["objects"].append(large)
    spec["groups"].append(_box("Large", [-1, 0, 0], large["span_xyz"]))
    scene = Scene.load(compile_spec(spec, tmp_path / "ref", binding, "genshin"))

    def select():
        return assets.select_focal_uids(binding, scene, obs, 1, hero_library=tmp_path / "none")

    assert select() == ["Large"]
    crop = assets._crop(large, obs, set())
    assert len(crop) <= hp.MAX_BYTES
    for png in (crop, hp._normalize_png(crop)):
        with Image.open(BytesIO(png)) as image:
            assert image.size == (2048, 205)  # The calibrated crop was 4200 by 420.
    monkeypatch.setattr(hp, "MAX_BYTES", len(crop) - 1)
    assert assets._crop(large, obs, set()) is None
    assert select() == ["DiningChair"]


def test_focal_selection_skips_malformed_local_hero(room, tmp_path):
    spec, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path / "cap"))
    doc, binary = load_glb((BUNDLED / CHAIR["file"]).read_bytes())
    doc["materials"] = [None] * len(doc["materials"])
    raw = encode_glb(doc, binary)
    (tmp_path / CHAIR["file"]).write_bytes(raw)
    entry = dict(CHAIR, sha256=sha256(raw).hexdigest())
    write(tmp_path / "index.json", dict(version=1, assets=[entry]))
    scene = Scene.load(compile_spec(spec, tmp_path / "ref", binding, "genshin"))
    assert assets.select_focal_uids(binding, scene, obs, 1, hero_library=tmp_path) == ["DiningChair"]


@pytest.mark.parametrize("kind", ["http", "command", "tripo", "meshy"])
def test_generator_config_separates_cache_without_recording_secrets(kind, cloud_request, tmp_path, monkeypatch):
    secret = "private-key-value"
    monkeypatch.setenv("AUTH_VARIABLE", secret)
    generator = Provider((BUNDLED / CHAIR["file"]).read_bytes())

    def request(name):
        url = f"https://{name}.example/gen"
        if kind == "http":
            provider = hp.HttpHeroProvider(url, auth_env="AUTH_VARIABLE")
            assert provider.config_fingerprint() == dict(endpoint_url=url, concept_url=None)
        elif kind == "command":
            provider = hp.CommandHeroProvider(["run-generator", name])
            assert provider.config_fingerprint() == dict(argv=["run-generator", name])
        else:
            cls = hp.TripoHeroProvider if kind == "tripo" else hp.MeshyHeroProvider
            provider = cls(api_key=secret, base_url=url)
            assert provider.config_fingerprint() == dict(base_url=url)
        provider.image_to_3d = generator.image_to_3d
        _, decision, pending = cloud_request(provider)
        if pending:
            assets._publish(tmp_path, decision, pending)
        key = decision["asset_id"]
        record = tmp_path / "requests" / key
        digest = sha256(assets._canonical(provider.config_fingerprint())).hexdigest()
        assert read(record)["request"]["config_sha256"] == digest
        for private in (secret, "AUTH_VARIABLE", url, "run-generator"):
            assert private not in record.read_text()
        return key

    first = request("first")
    assert request("second") != first
    monkeypatch.setenv("AUTH_VARIABLE", "rotated")
    assert request("first") == first
    assert generator.calls == ["3d", "3d"]


@pytest.mark.parametrize("legacy_version", [None, 1, 2])
def test_old_sanitizer_request_only_replays_with_exact_pin(cloud_request, tmp_path, legacy_version):
    original = (BUNDLED / CHAIR["file"]).read_bytes()
    provider = Provider(original)
    clean, decision, (blobs, request) = cloud_request(provider)
    assert clean != original and request["recipe"] == assets.VERSION == 1
    assert request.pop("sanitizer") == assets.SANITIZER_VERSION == 3
    if legacy_version is not None:
        request["sanitizer"] = legacy_version
    legacy = sha256(assets._canonical(request)).hexdigest()
    hashes = dict(decision["cache_hashes"], glb=sha256(original).hexdigest())
    pin = dict(decision, asset_id=legacy, cache_hashes=hashes)
    assets._publish(tmp_path, pin, (dict(blobs, glb=original), request))
    with pytest.raises(ValueError, match="sanitizer"):
        assets._cached(tmp_path, legacy)
    assert cloud_request(None, pin) == (original, pin, None)
    fresh, current, pending = cloud_request(provider, pin)
    assert fresh == clean and current == decision and current["asset_id"] != legacy
    assert pending and provider.calls == ["concept", "3d"] * 2
    (tmp_path / hashes["glb"]).write_bytes(clean)
    with pytest.raises(ValueError, match="Corrupt cache bytes"):
        cloud_request(None, pin)


def test_offline_restyle_uses_external_hero_cache(room, tmp_path, monkeypatch):
    from scenon.create.restyle import restyle_scene

    work, cache = tmp_path / "work", tmp_path / "external"
    spec, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path / "cap"))
    provider = Provider((BUNDLED / CHAIR["file"]).read_bytes())
    plan = _resolve(room, work, hero_provider=provider, cloud_uids=["DiningChair"], hero_cache=cache)
    assert plan.data["assets"]["DiningChair"]["route"] == CLOUD
    for name, value in zip(("stage1_observation", "stage2_binding", "stage3_spec"), (obs, binding, spec)):
        write(work / (name + ".json"), value)
    monkeypatch.setattr(assets, "_cloud", lambda *a, **kw: pytest.fail("unexpected generation"))
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")
    def deliver_draft(scene, dest, *args, **kwargs):
        dest.mkdir()
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", deliver_draft)
    dest = tmp_path / "out"
    with pytest.raises(ValueError, match="requires hero_cache"):
        restyle_scene(work, dest, style="endfield")
    (work / "hero_cache").mkdir()  # Explicit cache takes precedence, even when the default exists.
    result = restyle_scene(work, dest, style="endfield", hero_cache=cache)
    assert result["status"] == "ok" and result["hero_count"] == 1 and result["usage"] == []
    assert result["geometry_preserved"] and result["route_preserved"]
    digest = plan.data["assets"]["DiningChair"]["cache_hashes"]["sheet"]
    (cache / digest).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corrupt cache bytes"):
        restyle_scene(work, tmp_path / "tampered", style="endfield", hero_cache=cache)


def test_all_pairs_contact_and_attachment(room,tmp_path):
    spec,binding,obs = room
    for uid,x in [("A",-1.),("B",-.9),("C",-.8)]:
        spec["groups"].append(_box(uid,[x,0,0],[.4,.5,.4]))
        binding["objects"].append(dict(uid=uid, role="locked"))
    ref = _compile(room,tmp_path,procedural_plan(binding))
    first = Scene.load(ref)
    diag = diagnose(ref,obs,binding,"genshin",reference=first)
    assert diag["collisions"] == [["A","B"],["A","C"],["B","C"]]
    binding["relations"] = [dict(kind="attach",parent="A",child="B"), dict(kind="attach",parent="B",child="C")]
    diag = diagnose(ref,obs,binding,"genshin",reference=first)
    assert diag["attachment_exemptions"] == [["A","B"],["B","C"]]
    assert diag["collisions"] == [["A","C"]]
    binding["relations"] = [dict(kind="contact",parent="A",child="B")]
    with pytest.raises(ValueError,match="normal"):
        _locked_and_relations(first,binding)


def test_normal_and_exposures(tmp_path):
    cap = _make_synthetic_capture(tmp_path/"cap")
    obs = dict(ceiling_y=2.7,t_canon=np.eye(4).tolist(),floor_bounds=[-3,3,-3,3],key_views=[dict(frame=2)],
               partition=evaluation_partition(Capture(cap).poses), camera_floor_path=[[0,0],[0,1]])
    raw = dict(objects=[dict(uid=k,role="editable",anchors=[dict(frame=1,u=90,v=70)]) for k in ("A B","C")],
               relations=[dict(kind="contact",parent="A B",child="C",normal=[4,0,0])],
               walk_task=dict(start=dict(frame=4,u=55,v=85)))
    binding = lift_binding(Capture(cap,load_sparse=False),obs,raw,forced_style="genshin",intent="place")
    assert binding["relations"][0]["normal"] == [1,0,0]
    binding["objects"][0]["evidence"] = ["f000"]
    exposure = exposure_record(obs,binding,[3,11])
    tm.creation.box().export(tmp_path/"Room.glb")
    audit = {}
    metrics = _depth_metrics(tmp_path,obs,cap,split_key="test",exposure=exposure,audit=audit)
    assert audit["remaining_ids"] == audit["scored_ids"] == metrics["views"] == [6,7]
    exposure["provider_crop_frames"] += [6,7]
    assert _depth_metrics(tmp_path,obs,cap,split_key="test",exposure=exposure,audit=audit) is None
    assert audit["remaining_ids"] == [] and audit["count"] == 0 and audit["reason"]


def _floor(parts):
    scene = Scene()
    for i,mesh in enumerate(parts):
        scene.add_world(f"Floor{i}",None,np.eye(4),mesh,{})
    return scene


def test_walk_union_hole_islands_and_rotation():
    slab = tm.creation.box([4,.1,4])
    slab.apply_transform(tm.transformations.rotation_matrix(np.pi/4,[0,1,0]))
    scene = _floor([slab])
    assert not check_walk_corridor(scene,[2,2],[2,2.4],{})["reachable"]
    assert check_walk_corridor(scene,[0,1],[0,-1],{})["reachable"]
    parts = [tm.creation.box([1.9,.1,4]).apply_translation([x,0,0]) for x in (-1.05,1.05)]
    assert not check_walk_corridor(_floor(parts),[-1,0],[1,0],{})["reachable"]
    parts.extend(tm.creation.box([2,.1,1.5]).apply_translation([0,0,z]) for z in (-1.25,1.25))
    scene = _floor(parts)
    assert check_walk_corridor(scene,[-1,0],[1,0],{})["reachable"]
    assert not check_walk_corridor(scene,[0,0],[1,0],{})["reachable"]
    player,routes = _plan_walk_route(scene,[-1,0],[1,0],{},strict=True)
    assert routes and abs(routes[0]["from"][1]) > .6


def test_endpoint_limit(monkeypatch):
    scene = _floor([tm.creation.box([4, .1, 4])])
    for displacement in (.449,.451):
        monkeypatch.setattr("scenon.create.corridor._walk_waypoints",
                            lambda *a, **kw: ([[0,0],[0,1+displacement]],0))
        if displacement < .45:
            assert _plan_walk_route(scene,[0,0],[0,1],{},strict=True)[0]["walk_m"] == 1.449
        else:
            with pytest.raises(ValueError,match="0.45"):
                _plan_walk_route(scene,[0,0],[0,1],{},strict=True)


def test_hybrid_archive(room,tmp_path):
    spec,binding,obs = room
    table = next(o for o in INDEX if o["class"]=="table")
    spec["groups"].append(_box("Table",[-1.35,0,-.1],table["span_xyz"]))
    binding["objects"].append(dict(uid="Table",role="locked",span_xyz=table["span_xyz"]))
    h = table["span_xyz"][1]
    spec["groups"].extend([_box("Book",[-1.35,h,0],[.31,.05,.26]),
                           _box("Cup",[-1.35,h+.05,0],[.08,.08,.08])])
    binding["objects"].extend(dict(uid=k,role="editable") for k in ("Book","Cup"))
    binding["relations"] = [dict(kind="support",parent="Table",child="Book"),
                            dict(kind="support",parent="Book",child="Cup")]
    binding["probe"] = dict(uid="DiningChair")
    binding["walk_task"] = dict(start_xz=[.1,1.6],end_xz=[.1,-1.6])
    plan = _resolve(room,tmp_path)
    assert all(plan.data["assets"][uid]["route"] == LOCAL for uid in ("Table","DiningChair")), plan.data
    assert not plan.data["accepted"]["relation_failures"]
    scene = _compile(room,tmp_path,plan)
    settings = build_delivery_settings(scene,obs,binding,"genshin",tmp_path)
    report = deliver(scene,tmp_path/"out","genshin",_require_godot(),settings=settings)
    assert report["save"]["moved"] == report["reopen"]["moved"] == ["DiningChair"]
    assert report["save"]["locked"] == 2 and report["reopen"]["save_roundtrip"]
    assert report["save"]["pid"] != report["reopen"]["pid"]
    assert report["probe_intersections"] == {"before": [], "after": []}
    # Rebuild from the portable Source with permissions flipped. The loaded
    # table now carries the entire support chain, with the rotated chair fixed.
    overrides = tmp_path/"flip.json"
    write(overrides,dict(locked=["Floor","DiningChair"], editable=["Table","Book","Cup"],
                         probe=dict(uid="Table",shift=[-.065,0,0])))
    flipped = deliver(tmp_path/"out/Source",tmp_path/"flip","genshin",_require_godot(),settings=overrides)
    assert flipped["save"]["moved"] == flipped["reopen"]["moved"] == ["Table","Book","Cup"]
    assert flipped["reopen"]["locked"] == 2 and flipped["reopen"]["save_roundtrip"]


def test_reject_new_intersection_between_locked_assets(room, tmp_path):
    spec, binding, obs = room
    table = next(o for o in INDEX if o["class"] == "table")
    w,h,d = table["span_xyz"]
    # A procedural trestle with a gap in the top. The continuous hero slab
    # would pass through the mounted block despite identical exterior bounds.
    spec["groups"] += [
        dict(uid="Table", at=[-1.3,0,0], parts=[
            dict(op="box", size=[.12,h,d], at=[side*(w/2-.06),h/2,0]) for side in (-1,1)]),
        _box("Block",[-1.3,h-.03,0],[.08,.08,.08]),
    ]
    binding["objects"] += [dict(uid="Table",role="locked"),dict(uid="Block",role="static")]
    binding["walk_task"] = dict(start_xz=[.1,1.6], end_xz=[.1,-1.6])
    plan = _resolve(room,tmp_path)
    row = plan.data["assets"]["Table"]
    assert row["route"] == FALLBACK and "collision" in row["fallback_reason"]
    assert plan.data["accepted"]["collisions"] == []


def test_resume_rechecks_stale_passing_geometry(room,tmp_path):
    spec, binding, obs = room
    # The draft box fills the space between the chair legs.
    spec["groups"].append(_box("Block",[1,.12,0],[.05,.05,.05]))
    binding["objects"].append(dict(uid="Block",role="locked"))
    work = tmp_path/"work"

    def run(plan):
        scene = _compile(room,work,plan)
        return refine_scene(spec,scene,obs,binding,"genshin",work,max_rounds=0,resume=True,asset_plan=plan)[2]

    plan = _resolve(room,work)
    assert plan.data["assets"]["DiningChair"]["route"] == LOCAL
    assert run(plan)["final_hard_failures"] == 0
    path = work/"rounds/r0/diagnosis.json"
    draft = read(path)
    assert read(path.with_name("meta.json"))["asset_plan_sha256"] == plan.digest
    # Same plan and geometry, stale refinement policy. Only the diagnosis must be regenerated.
    meta = read(path.with_name("meta.json"))
    write(path, dict(draft, refinement_policy_version=4, hard_failures=99))
    assert run(plan)["v0_hard_failures"] == 0
    assert read(path) == draft and read(path.with_name("meta.json")) == meta
    assert run(plan)["final_diagnosis"]["geometry_sha256"] == draft["geometry_sha256"]
    fallback = _resolve(room,work,hero_library=tmp_path/"missing",resume=True)
    assert run(fallback)["v0_hard_failures"] == 1
    assert read(path)["collisions"] == [["Block","DiningChair"]]
    assert read(path)["geometry_sha256"] != draft["geometry_sha256"]
    write(path,draft)
    assert run(fallback)["v0_hard_failures"] == 1


def test_implicit_floor_support_uses_geometry(room, tmp_path):
    spec, binding, obs = room
    spec["groups"][0]["uid"] = "MainFloor"
    plan = procedural_plan(binding)
    scene = _compile(room, tmp_path, plan)
    ref = Scene.load(scene)
    assert not diagnose(scene, obs, binding, "genshin", reference=ref)["relation_failures"]
    spec["groups"][1]["at"][1] += .12
    lifted = _compile(room, tmp_path, plan)
    diag = diagnose(lifted, obs, binding, "genshin", reference=ref)
    assert diag["relation_failures"] == [dict(kind="support", parent="MainFloor", child="DiningChair")]


def test_support_and_contact_gates(room,tmp_path):
    spec,binding,obs = room
    spec["groups"].extend([_box("A",[-1.5,0,0],[.4,.4,.4]),_box("B",[-1.1,0,0],[.4,.4,.4])])
    binding["objects"].extend(dict(uid=k,role="editable") for k in ("A","B"))
    binding["relations"] = [dict(parent="A",child="B",kind="contact",normal=[1.,0.,0.])]
    scene = _compile(room,tmp_path,procedural_plan(binding))
    ref = Scene.load(scene)
    assert not diagnose(scene,obs,binding,"genshin",reference=ref)["relation_failures"]
    spec["groups"][-1]["at"] = [-1.,.03,0]
    changed = _compile(room,tmp_path,procedural_plan(binding))
    failures = diagnose(changed,obs,binding,"genshin",reference=ref)["relation_failures"]
    assert {r["kind"] for r in failures} == {"support","contact"}


@pytest.mark.parametrize("allow", ["Chair", b"Chair", ["C", ""], [None], None, {"C": False}])
def test_provider_needs_explicit_complete_uids(room, tmp_path, allow):
    spec, binding, obs = room
    spec["groups"][1]["uid"] = binding["objects"][0]["uid"] = "C"
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path/"cap"))
    provider = Provider(b"bad")
    with pytest.raises(ValueError, match="cloud_uids"):
        _resolve(room, tmp_path, hero_provider=provider, cloud_uids=allow)
    assert not provider.calls


def test_no_library_or_cache_links(tmp_path):
    from scenon.create.assets import _atomic, _cached, _local, _ranked, _canonical

    root = tmp_path/"lib"
    root.mkdir()
    index = root/"index.json"
    write(root/"real.json", dict(version=1, assets=[CHAIR]))
    index.symlink_to(root/"real.json")
    with pytest.raises(ValueError):
        _ranked(index, "chair", np.ones(3))
    shutil.copy(BUNDLED/CHAIR["file"], root/"real.glb")
    (root/CHAIR["file"]).symlink_to(root/"real.glb")
    with pytest.raises(ValueError):
        _local(index, CHAIR)
    with pytest.raises(ValueError):
        _local(index, dict(CHAIR, file="../external.glb"))

    cache = tmp_path/"cache"
    cache.mkdir()
    external = tmp_path/"external"
    external.mkdir()
    payload = b"sample"
    digest = sha256(payload).hexdigest()
    request = dict(crop=digest, sanitizer=assets.SANITIZER_VERSION)
    key = sha256(_canonical(request)).hexdigest()
    record = dict(request=request, hashes=dict.fromkeys(("crop", "sheet", "glb"), digest))
    write(external/key, record)
    (cache/"requests").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError):
        _atomic(cache/"requests"/key, b"removed")
    assert read(external/key) == record
    (cache/digest).write_bytes(payload)
    with pytest.raises(ValueError):
        _cached(cache, key)
    (cache/"requests").unlink()
    (cache/"requests").mkdir()
    (cache/"requests"/key).symlink_to(external/key)
    with pytest.raises(ValueError):
        _cached(cache, key)
    (cache/"requests"/key).unlink()
    write(cache/"requests"/key, record)
    assert _cached(cache, key)[0] == payload
    (cache/digest).rename(external/digest)
    (cache/digest).symlink_to(external/digest)
    with pytest.raises(ValueError):
        _cached(cache, key)
    with pytest.raises(ValueError):
        _atomic(cache/digest, b"bad")
    assert (external/digest).read_bytes() == payload


@pytest.mark.parametrize("defect", ["rgb", "depth", "directory", "escape", "nonfile"])
def test_crop_cannot_read_untrusted_raster(room, tmp_path, defect):
    from scenon.create.assets import _crop

    cap = _make_synthetic_capture(tmp_path/"cap")
    room[2]["capture_dir"] = str(cap)
    meta = read(cap/"transforms.json")
    frame = meta["frames"][0]
    if defect in ("rgb", "depth", "directory"):
        entry = cap/("images" if defect == "directory" else frame["file_path" if defect == "rgb" else "depth_file_path"])
        entry.rename(tmp_path/"external")
        entry.symlink_to(tmp_path/"external", target_is_directory=defect == "directory")
    else:
        shutil.copy(cap/frame["file_path"], tmp_path/"external.jpg")
        frame["file_path"] = "../external.jpg" if defect == "escape" else "images"
        write(cap/"transforms.json", meta)
    with pytest.raises(ValueError):
        _crop(room[1]["objects"][0], room[2], set())


def test_heldout_refuses_incomplete_or_overlapping_data(tmp_path):
    cap = _make_synthetic_capture(tmp_path/"cap")
    tm.creation.box().export(tmp_path/"Room.glb")
    part = evaluation_partition(Capture(cap).poses)
    obs = dict(t_canon=np.eye(4).tolist(), key_views=[dict(frame=1)], partition=part)
    saved = dict(key_views=[0], provider_crop_frames=[6], evidence=[7])
    reasons = exposure_record(obs, dict(exposure_frames=saved), [11])
    assert reasons["key_views"] == [0, 1] and reasons["provider_crop_frames"] == [6, 11]
    assert reasons["evidence"] == [7] and saved["key_views"] == [0]

    def score(**kwargs):
        return _depth_metrics(tmp_path, obs, cap, split_key="test", **kwargs)

    assert score(exposure={})["views"]
    assert score(exposure=reasons) is None
    assert score(exposure=None, complete=False) is None
    assert score(exposure=None) is None
    assert score(exposure={}, complete=False) is None
    assert score(exposure={"walk": [100]}) is None
    for invalid in [part["fit"], part["guard"], [100], [-1], [False], [0, 0]]:
        obs["partition"] = dict(part, test=invalid)
        assert score(exposure={}) is None


@pytest.mark.parametrize("reverse", [False, True])
def test_strict_snap_does_not_cross_wall(reverse):
    scene = _floor([tm.creation.box([4.8, .1, 4.8])])
    wall = tm.creation.box([.02, 2, 4.8]).apply_translation([0, 1, 0])
    scene.add_world("Wall", None, np.eye(4), wall, {})
    # Force the nearest free cell onto the opposite side of the divider.
    block = tm.creation.box([2, 1, 4.8]).apply_translation([-1.4, .5, 0])
    scene.add_world("Block", None, np.eye(4), block, {})
    ends = [[-.04, 0], [1.5, 0]]
    if reverse:
        ends.reverse()
    assert check_walk_corridor(scene, *ends, {})["reachable"]
    assert not check_walk_corridor(scene, *ends, {}, strict=True)["reachable"]
    with pytest.raises(ValueError, match="connector"):
        _plan_walk_route(scene, *ends, {}, strict=True)


@pytest.mark.parametrize("split", [False, True])
def test_implicit_support_on_deck_union(room, tmp_path, split):
    spec, binding, obs = room
    chair = spec["groups"][1]
    chair["at"][0] = 0.
    slabs = [_box("Deck", [0, -.18, 0], [5, .18, 5])]
    if split:
        slabs = [_box(f"Deck{i}", [x, -.18, 0], [2.5, .18, 5]) for i, x in enumerate((-1.25, 1.25))]
    spec["groups"] = [*slabs, chair]
    plan = procedural_plan(binding)
    ref = Scene.load(_compile(room, tmp_path/"draft", plan))
    chair["at"][1] = .30
    changed = _compile(room, tmp_path/"after", plan)
    failures = diagnose(changed, obs, binding, "genshin", reference=ref)["relation_failures"]
    assert [(r["kind"], r["child"]) for r in failures] == [("support", "DiningChair")]


def test_front_must_agree_when_declared_twice():
    raw = (BUNDLED/CHAIR["file"]).read_bytes()
    with pytest.raises(ValueError, match="front"):
        fit_asset(raw, CHAIR["span_xyz"], entry=dict(CHAIR, front="+Z"))
    index = dict(CHAIR)
    del index["front"]
    assert fit_asset(raw, CHAIR["span_xyz"], entry=index)["uniform_scale"] == pytest.approx(1.)


def test_huge_implicit_accessor_rejected_before_allocation(monkeypatch):
    doc, binary = load_glb(BUNDLED/CHAIR["file"])
    i = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    doc["accessors"][i] = dict(type="VEC3", componentType=5126, count=10**12)
    monkeypatch.setattr(np, "zeros", lambda *a, **kw: pytest.fail("allocated an unchecked accessor"))
    with pytest.raises(ValueError, match="count"):
        array(doc, binary, i)


@pytest.mark.parametrize("limit", ["MAX_VERTICES", "MAX_TRIANGLES", "MAX_IMAGE_EDGE", "MAX_PIXELS",
                                   "MAX_HERO_BYTES", "MAX_DEPTH"])
def test_import_budget(monkeypatch, limit):
    from scenon.creation import hero

    doc, binary = load_glb(BUNDLED/CHAIR["file"])
    doc["asset"]["generator"] = limit  # Distinct uncached inputs.
    monkeypatch.setattr(hero, limit, 1)
    with pytest.raises(ValueError, match="budget|depth"):
        fit_asset(encode_glb(doc, binary), CHAIR["span_xyz"])


def test_native_hero_masks_and_data_maps(room, tmp_path):
    lib = tmp_path/"library"
    lib.mkdir()
    doc, binary = load_glb(BUNDLED/CHAIR["file"])
    mat = doc["materials"][0]
    mat["alphaMode"] = "MASK"
    pbr = mat["pbrMetallicRoughness"]
    mat["emissiveTexture"] = dict(pbr["baseColorTexture"])
    originals = {}
    for i, (role, info) in enumerate([("albedo", pbr["baseColorTexture"]), ("normal", mat["normalTexture"]),
                                     ("orm", pbr["metallicRoughnessTexture"])]):
        pixels = np.random.default_rng(i).integers(0, 256, (19+i, 31+i, 4), dtype="u1")
        pixels[..., 3] = (pixels[..., 3] > 128)*255
        buf = BytesIO()
        Image.fromarray(pixels).save(buf, "PNG")
        doc["images"][doc["textures"][info["index"]]["source"]]["bufferView"] = append_bytes(doc, binary, buf.getvalue())
        originals[role] = pixels
    originals["emission"] = originals["albedo"]
    raw = encode_glb(doc, binary)
    (lib/CHAIR["file"]).write_bytes(raw)
    write(lib/"index.json", dict(version=1, assets=[dict(CHAIR, sha256=sha256(raw).hexdigest())]))
    plan = _resolve(room, tmp_path, hero_library=lib)
    assert plan.data["assets"]["DiningChair"]["route"] == LOCAL, plan.data
    scene = _compile(room, tmp_path, plan)
    config = read(scene/"world.json")
    texture_manifest(scene/"world.glb", config)
    updated, data = load_glb(scene/"world.glb")
    part = next(k for k in config["parts"] if k.startswith("DiningChair_") and k.endswith("_0"))
    key = config["parts"][part]["material_id"]
    for role, pixels in originals.items():
        source = next(i for i, image in enumerate(updated["images"]) if image["name"] == f"{key}_{role}")
        result = np.asarray(Image.open(BytesIO(embedded_image(updated, data, source))))
        assert config["texture_manifest"]["dimensions"][key][role] == list(pixels.shape[1::-1])
        if role == "albedo":
            np.testing.assert_array_equal(result[..., 3], pixels[..., 3])
        else:
            np.testing.assert_array_equal(result, pixels)


@pytest.mark.parametrize("role", ["locked", "static"])
def test_fixed_props_never_consume_focal_slot_or_reach_cloud(room, tmp_path, role):
    spec, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path / "cap", n_frames=1))
    spec["groups"].append(_box("LargeChair", [-1.6, 0, 0], [1.1, 1, 1]))
    binding["objects"].append(dict(binding["objects"][0], uid="LargeChair", role=role))
    scene = Scene.load(compile_spec(spec, tmp_path / "ref", binding, "genshin"))
    assert assets.select_focal_uids(binding, scene, obs, 1, hero_library=tmp_path / "none") == ["DiningChair"]
    provider = Provider(b"unused")
    _resolve(room, tmp_path / "work", hero_provider=provider, cloud_uids=["LargeChair"])
    assert not provider.calls
