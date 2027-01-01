"""Native industrial heroes, focal selection and offline provider pin replay."""
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
import socket
from threading import Thread

import numpy as np
import pytest
from scipy.spatial import ConvexHull
import trimesh as tm

from scenon.adapters.hero_providers import HttpHeroProvider
from scenon.cli import main
from scenon.core.glb import digest, encode_glb, load_glb
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.create import assets, pipeline
from scenon.create.compile import compile_spec
from scenon.creation import hero
from scenon.creation.hero_sanitize import sanitize_generated_glb
from scenon.creation.restyle import assert_geometry_preserved
from scenon.delivery.textures import texture_manifest
from scenon.style import endfield
from scenon.tests.test_create import _make_synthetic_capture
from scenon.tests.test_hero_assets import CHAIR, _box, room


ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "scenon/creation/endfield_hero_library"
INDEX = read(LIB / "index.json")["assets"]
BY_ID = {e["id"]: e for e in INDEX}


def test_library_identity():
    assert len(BY_ID) == len(INDEX) == 12
    assert assets._library_style(LIB/"index.json") == "endfield"
    assert assets._library_style(assets.BUNDLED/"index.json") == "genshin"
    assert digest(assets.BUNDLED/"index.json") == "8301e37252d13e34b24b478604750eea0f83c8f6c0ce8d0e593f139c8047f3c5"


@pytest.mark.parametrize("entry", INDEX, ids=lambda e: e["id"])
def test_industrial_assets(entry):
    path = LIB / entry["file"]
    assert path.name == entry["id"] + ".glb" and path.stat().st_mode & 0o777 == 0o644
    assert entry["styles"] == ["endfield"] and digest(path) == entry["sha256"]
    raw = path.read_bytes()
    surfaces, extras = hero._decode(raw)
    assert extras["up"] == entry["up"] == "+Y" and extras["front"] == entry["front"] == "-Z"
    meta = extras["creation"]
    assert meta["style"] == meta["texture_manifest"]["style"] == "endfield"
    assert meta["texture_manifest"]["version"] == endfield.VERSION
    assert texture_manifest(path, meta)
    for attrs, mat, tiles in surfaces:
        assert "TEXCOORD_0" in attrs
        if mat["extras"]["family"] != "emissive":
            assert set(tiles) == {"albedo", "normal", "orm"}
            assert tiles == endfield.bake(mat["extras"]["material_id"])
    points = np.vstack([a["POSITION"] for a, _, _ in surfaces])
    np.testing.assert_array_equal(np.ptp(points, axis=0), entry["span_xyz"])
    assert points[:,1].min() == 0
    assert hero.fit_asset(raw, entry["span_xyz"], entry=entry)["uniform_scale"] == 1


def test_sideboard_indicator_is_embedded():
    raw = (LIB / BY_ID["ef_sideboard_low_01"]["file"]).read_bytes()
    wood, lights = [], []
    for attrs, mat, _ in hero._decode(raw)[0]:
        family = mat["extras"]["family"]
        if family in ("wood", "emissive"):
            vertices = attrs["POSITION"]
            mesh = tm.Trimesh(vertices, np.arange(len(vertices)).reshape(-1, 3))
            (wood if family == "wood" else lights).extend(mesh.split())

    # Identify the central panel, dividers and low lights independently of mesh order.
    panel, = [p for p in wood if np.allclose(p.bounds.mean(0), [0, .142, -.186])]
    supports = [p for p in wood if np.isclose(abs(p.bounds.mean(0)[0]), .235)]
    studs = [p for p in lights if np.isclose(p.bounds.mean(0)[1], .142)]
    assert len(supports) == 2 and len(studs) == 5

    def embedded(part, solid):
        # These chamfered solids are convex. Check actual vertices against all face planes.
        planes = ConvexHull(solid.vertices).equations
        distances = part.vertices @ planes[:, :3].T + planes[:, 3]
        return np.any(distances.max(axis=1) < -1e-6)

    assert all(embedded(panel, support) for support in supports)
    assert all(embedded(stud, panel) for stud in studs)


def test_calibrated_targets():
    dining = ROOT / "outputs/creation85a_v4/dining/work_genshin/asset_plan.json"
    living = ROOT / "outputs/creation85a_v5/living/work_genshin/asset_plan.json"
    if dining.exists():
        chairs = [r["target_span_xyz"] for r in read(dining)["assets"].values()
                  if r["asset_id"] == "dining_chair_01"]
    else:
        chairs = [[.481882,.958465,.505196]]*8 + [[.477918,.956464,.504235]]*2
    assert len(chairs) == 10
    targets = [("ef_dining_chair_01", span) for span in [*chairs, [.48,.94,.55]]]
    pins = read(living)["assets"] if living.exists() else {}
    for uid, key, default in [
        ("ForegroundSofa", "ef_sofa_compact_01", [2.059,1.190993,1.190300]),
        ("LeftSofa", "ef_sofa_modular_01", [2.356,.97654,1.102235]),
        ("SideTable", "ef_side_table_rect_01", [.82,.747,.6215]),
        ("SmallChest", "ef_chest_case_01", [.23,.16534,.196035]),
    ]:
        targets.append((key, pins[uid]["target_span_xyz"] if pins else default))
    for key, span in targets:
        entry = BY_ID[key]
        assert assets._ranked(LIB/"index.json", entry["class"], np.array(span), "endfield")[0] == entry
        fit = hero.fit_asset((LIB/entry["file"]).read_bytes(), span, entry=entry)
        assert max(abs(np.array(fit["span_xyz"])/span-1)) <= .1


def _resolve(room, work, **options):
    spec, binding, observation = room
    ref = compile_spec(spec, work/"reference", binding, binding["style"], asset_plan=assets.procedural_plan(binding))
    return assets.resolve_asset_plan(spec, ref, observation, binding, work, **options)


def test_rectangular_table_supports_offset_lamp(room, tmp_path):
    spec, binding, _ = room
    # Living places the lamp 20.5 cm to the right of the tabletop center.
    spec["groups"][1:] = [_box("SideTable", [1,0,0], [.82,.747,.6215]),
                          _box("TableLamp", [1.205,.747,-.041], [.13,.60,.13])]
    binding.update(style="endfield", objects=[dict(uid="SideTable", role="editable"),
                                             dict(uid="TableLamp", role="editable")],
                   relations=[dict(kind="support", parent="SideTable", child="TableLamp")])
    plan = _resolve(room, tmp_path)
    assert plan.data["assets"]["SideTable"]["asset_id"] == "ef_side_table_rect_01"
    assert not plan.data["accepted"]["relation_failures"]


def test_native_and_legacy_replay(room, tmp_path):
    spec, binding, _ = room
    old = _resolve(room, tmp_path/"old")
    converted = assets.replay_asset_plan(old.data, spec, binding, source_style="genshin", target_style="endfield")
    uid = "DiningChair"
    assert converted.data["assets"][uid]["industrial_override"]
    binding["style"] = "endfield"
    native = _resolve(room, tmp_path/"native")
    assert native.data["assets"][uid]["asset_id"] == "ef_dining_chair_01"
    assert "industrial_override" not in native.data["assets"][uid]
    legacy = converted.data
    legacy["binding_sha256"] = native.data["binding_sha256"]
    for source in (native.data, legacy):
        exact = assets.replay_asset_plan(source, spec, binding, source_style="endfield", target_style="endfield")
        assert exact.data == source
        original = compile_spec(spec, tmp_path/"original", binding, "endfield", asset_plan=exact)
        back = assets.replay_asset_plan(source, spec, binding, source_style="endfield", target_style="genshin")
        assert back.sources == exact.sources and "industrial_override" not in back.data["assets"][uid]
        other = compile_spec(spec, tmp_path/"back", dict(binding, style="genshin"), "genshin", asset_plan=back)
        assert_geometry_preserved(Scene.load(original), Scene.load(other))


def test_focal_order_local_fit_and_depth(room, tmp_path, monkeypatch):
    spec, binding, obs = room
    binding["style"] = "endfield"
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path/"capture"))
    obj = binding["objects"][0]
    for uid, size in [("Zulu", [1,1,1]), ("Alpha", [1,1,1]), ("WideChair", [2,1,1]),
                      ("Invisible", [4,4,4]), ("Invalid", [5,5,5])]:
        spec["groups"].append(_box(uid, [0,0,0], size))
        binding["objects"].append(dict(obj, uid=uid, span_xyz=[.1,.1,.1]))
    binding["objects"][-2]["lifted_anchors"] = []
    binding["objects"][-1]["lifted_anchors"] = [
        {}, dict(frame=-1, pixel=[10,10]), dict(frame=0, pixel=[160,120]),
        *(dict(frame=0, pixel=[i,0]) for i in range(3))]
    binding["objects"].append(dict(obj, uid="Floor"))
    scene = Scene.load(compile_spec(spec, tmp_path/"ref", binding, "endfield"))
    depth = np.ones((120,160))
    depth[0,:3] = [0, np.inf, np.nan]
    monkeypatch.setattr(assets.Capture, "depth", lambda self, i: depth)
    assert assets.select_focal_uids(binding, scene, obs, 0) == []
    assert assets.select_focal_uids(binding, scene, obs, 9) == ["WideChair", "Alpha", "Zulu"]
    binding["objects"].reverse()
    assert assets.select_focal_uids(binding, scene, obs, 2) == ["WideChair", "Alpha"]
    assert assets.select_focal_uids(binding, scene, obs, 9, hero_library=tmp_path/"none")[-1] == "DiningChair"


def test_focal_slot_skips_missing_and_occluded_props(room, tmp_path, monkeypatch):
    spec, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path / "capture"))
    obj = binding["objects"][0]
    spec["groups"].append(_box("Occluded", [0, 0, 0], [3, 3, 3]))
    binding["objects"].append(dict(obj, uid="Occluded", lifted_anchors=[dict(frame=0, pixel=[20, 20])]))
    scene = Scene.load(compile_spec(spec, tmp_path / "ref", binding, "genshin"))
    binding["objects"].append(dict(obj, uid="Missing", span_xyz=[4, 4, 4]))
    depth = np.zeros((120, 160))
    depth[20, 20] = 1  # A valid anchor surrounded by unusable pixels.
    depth[32:, 44:] = 1
    monkeypatch.setattr(assets.Capture, "depth", lambda self, i: depth)
    assert assets.select_focal_uids(binding, scene, obs, 1, hero_library=tmp_path / "none") == ["DiningChair"]


@pytest.fixture(params=["loopback", "in_memory"])
def dirty_service(request):
    doc, binary = load_glb(assets.BUNDLED / CHAIR["file"])
    doc["asset"].pop("extras")
    doc["samplers"] = [dict(wrapS=33071, wrapT=33071)]
    for texture in doc["textures"]:
        texture["sampler"] = 0
    for mat in doc["materials"]:
        mat.update(alphaMode="BLEND", extensions={"KHR_materials_ior": {"ior": 1.5}})
    raw = encode_glb(doc, binary)
    calls = []

    def respond(path, payload):
        calls.append((path, payload))
        return raw if path == "/glb" else json.dumps({"image_png_b64": payload["image_png_b64"]}).encode()

    if request.param == "in_memory":
        def opener(req, timeout):
            return BytesIO(respond(req.selector, json.loads(req.data)))
        yield HttpHeroProvider("https://local.example/glb", concept_url="https://local.example/sheet",
                               opener=opener), raw, calls
        return

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = respond(self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    except PermissionError:
        pytest.skip("Loopback socket binding denied by the environment")
    with server:
        base = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
        thread.start()
        try:
            yield HttpHeroProvider(base+"/glb", concept_url=base+"/sheet"), raw, calls
        finally:
            server.shutdown()
            thread.join()


def test_sanitized_http_pin_and_offline_restyle(room, tmp_path, dirty_service, monkeypatch):
    provider, dirty, calls = dirty_service
    spec, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path/"cap"))
    work = tmp_path/"work"
    uid = "DiningChair"
    cache = work/"hero_cache"
    clean = sanitize_generated_glb(dirty)
    assert clean != dirty and hero._decode(clean)[1]["sanitized"]
    keys = set()
    for style, phrase in [("genshin", "hand-painted"), ("endfield", "industrial sci-fi hard-surface")]:
        binding["style"] = style
        plan = _resolve(room, work, hero_provider=provider, cloud_uids=[uid])
        row = plan.data["assets"][uid]
        assert row["route"] == assets.CLOUD, row
        assert plan.sources[uid] == clean == (cache/row["source_sha256"]).read_bytes()
        assert not (cache/sha256(dirty).hexdigest()).exists()
        assert phrase in calls[-2][1]["brief"]
        request = read(cache/"requests"/row["asset_id"])["request"]
        assert request["style"] == style and request["materials"] == assets.pack_profile(style)["material_version"]
        keys.add(row["asset_id"])
    assert len(keys) == 2 and [p for p, _ in calls] == ["/sheet", "/glb"]*2

    def forbidden(*args, **kwargs):
        pytest.fail("Unexpected network or generation during offline replay")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(assets, "_cloud", forbidden)
    original = compile_spec(spec, tmp_path/"original", binding, "endfield", asset_plan=plan)
    kwargs = dict(source_style="endfield", target_style="genshin")
    with pytest.raises(ValueError, match="Offline replay of cloud asset DiningChair requires hero_cache"):
        assets.replay_asset_plan(plan.data, spec, binding, **kwargs)
    replay = assets.replay_asset_plan(plan.data, spec, binding, hero_cache=cache, **kwargs)
    assert replay.sources == plan.sources
    for field in ("route", "asset_id", "cache_hashes", "source_sha256", "normalization", "target_span_xyz"):
        assert replay.data["assets"][uid][field] == row[field]
    other = compile_spec(spec, tmp_path/"other", dict(binding, style="genshin"), "genshin", asset_plan=replay)
    assert_geometry_preserved(Scene.load(original), Scene.load(other))

    # Reconstruct both the missing creation_build and target from the private cache.
    for name, value in zip(("stage1_observation", "stage2_binding", "stage3_spec"), (obs, binding, spec)):
        write(work/(name+".json"), value)
    monkeypatch.setattr("scenon.core.executables.godot_executable", lambda _: "unused")

    def fake_deliver(_source, output, *args, **kw):
        Path(output).mkdir(parents=True, exist_ok=True)
        return {}

    monkeypatch.setattr("scenon.delivery.build.deliver", fake_deliver)
    main(["restyle", str(work), str(tmp_path/"destination"), "--style", "genshin"])
    assert (tmp_path/"destination").is_dir()
    assert len(calls) == 4
    for patch in (dict(cache_hashes={}), dict(source_sha256="0"*64),
                  dict(normalization=dict(row["normalization"], uniform_scale=2))):
        tampered = plan.data
        tampered["assets"][uid].update(patch)
        with pytest.raises(ValueError):
            assets.replay_asset_plan(tampered, spec, binding, hero_cache=cache, **kwargs)
    (cache/row["source_sha256"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corrupt cache bytes"):
        assets.replay_asset_plan(plan.data, spec, binding, hero_cache=cache, **kwargs)


def test_create_cli_explicit_opt_in(tmp_path, monkeypatch):
    seen = []

    def create(*args, **kwargs):
        seen.append(kwargs)
        return dict(status="ok", scene_dir="scene")

    monkeypatch.setattr(pipeline, "create_world", create)
    monkeypatch.delenv("TRIPO_API_KEY", raising=False)
    common = ["create", "source", "dest", "--skip-deliver", "--intent", "Endfield"]
    for flags in ([], ["--hero-provider", "tripo"], ["--cloud-uids", "Lamp"],
                  ["--hero-provider", "none", "--cloud-focal", "3"]):
        main(common + flags)
        assert seen[-1]["hero_provider"] is None
    assert seen[0]["cloud_uids"] == () and seen[0]["cloud_focal"] == 0 and seen[0]["hero_cache"] is None
    main(common + ["--hero-provider", "command", "--hero-provider-cmd", 'generate "two words" {input_png}',
                   "--cloud-uids", "Alpha", "Beta", "--cloud-focal", "1", "--hero-cache", str(tmp_path)])
    assert seen[-1]["hero_provider"].argv == ("generate", "two words", "{input_png}")
    assert seen[-1]["cloud_uids"] == ["Alpha", "Beta"] and seen[-1]["cloud_focal"] == 1
    assert seen[-1]["hero_cache"] == tmp_path
    main(common + ["--hero-provider", "http", "--hero-provider-url", "https://example.org", "--cloud-focal", "1"])
    assert seen[-1]["hero_provider"].endpoint_url == "https://example.org"


def test_pipeline_focal_union(tmp_path, monkeypatch):
    from scenon.tests.test_create import _stub_runner

    with pytest.raises(ValueError, match="cloud_focal"):
        pipeline.create_world("missing", "dest", "room", cloud_focal=-1)

    class Resolved(Exception):
        pass

    def check(*args, **kwargs):
        assert kwargs["cloud_uids"] == {"AnchorLamp", "RedBox"}
        raise Resolved

    monkeypatch.setattr(pipeline, "resolve_asset_plan", check)
    with pytest.raises(Resolved):
        pipeline.create_world(_make_synthetic_capture(tmp_path/"capture"), tmp_path/"out", "room",
                              style="endfield", skip_deliver=True, runner=_stub_runner("toon"),
                              hero_provider=object(), cloud_uids=["AnchorLamp"], cloud_focal=1)
