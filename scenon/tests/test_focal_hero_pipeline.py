"""Regression tests for Direction C1 (two-stage cloud focal heroes) and C2 (versioned satin metal finish)."""
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import ssl
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import trimesh as tm

from scenon.adapters import concept_providers as cp, hero_http
from scenon.core import glb
from scenon.core.scene import Scene
from scenon.create import _hero_provider, assets
from scenon.create.author import compile_spec
from scenon.create.hero_concept import theme_hero_brief
from scenon.creation import construct, hero
from scenon.creation.hero_sanitize import sanitize_generated_glb
from scenon.delivery import textures
from scenon.style import handpainted


def _minimal_glb_bytes(mesh: tm.Trimesh, *, uv_collapsed: bool = False) -> bytes:
    """Build a minimal valid textured glTF binary (albedo-only) for geometry/replay tests."""
    pts = mesh.triangles.reshape(-1, 3).astype("<f4")
    uvs = np.zeros((len(pts), 2), "<f4") if uv_collapsed else np.tile(
        np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], "<f4"), (len(pts) // 3, 1),
    )
    buf = BytesIO()
    Image.new("RGB", (8, 8), (200, 40, 40)).save(buf, format="PNG")
    png = buf.getvalue()
    doc = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {}, "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}], "images": [], "accessors": [], "bufferViews": [], "buffers": [{}],
    }
    binary = bytearray()
    view = glb.append_bytes(doc, binary, png)
    doc["images"].append({"mimeType": "image/png", "bufferView": view})
    prim = doc["meshes"][0]["primitives"][0]
    prim["attributes"] = {
        "POSITION": glb.append_array(doc, binary, pts, "VEC3", 5126, 34962),
        "TEXCOORD_0": glb.append_array(doc, binary, uvs, "VEC2", 5126, 34962),
    }
    return sanitize_generated_glb(glb.encode_glb(doc, binary))


def test_ssl_context_fallback_and_explicit_env_fail_closed(monkeypatch):
    loaded = []

    class FakeCtx:
        verify_mode = ssl.CERT_REQUIRED
        check_hostname = True

        def load_verify_locations(self, *, cafile=None):
            loaded.append(cafile)

    monkeypatch.setattr(hero_http.ssl, "create_default_context", lambda: FakeCtx())
    monkeypatch.setattr(
        hero_http.ssl, "get_default_verify_paths",
        lambda: SimpleNamespace(cafile=None, capath=None,
                                openssl_cafile_env="SSL_CERT_FILE", openssl_capath_env="SSL_CERT_DIR"),
    )
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    real_is_file = hero_http.Path.is_file
    monkeypatch.setattr(hero_http.Path, "is_file", lambda self: str(self) == "/etc/ssl/cert.pem" or real_is_file(self))
    ctx = hero_http._ssl_context()
    assert loaded == ["/etc/ssl/cert.pem"]
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname is True

    # Explicit SSL_CERT_FILE / SSL_CERT_DIR pointing to nonexistent paths MUST fail closed!
    loaded.clear()
    monkeypatch.setenv("SSL_CERT_FILE", "/nonexistent/custom-ca.pem")
    with pytest.raises(ssl.SSLError):
        hero_http._ssl_context()
    assert loaded == []
    monkeypatch.delenv("SSL_CERT_FILE")
    monkeypatch.setenv("SSL_CERT_DIR", "/nonexistent/custom-ca-dir")
    with pytest.raises(ssl.SSLError):
        hero_http._ssl_context()
    assert loaded == []


def test_create_cli_composes_concept_and_hero_providers_and_rejects_empty_endpoint(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    monkeypatch.setenv("MESHY_API_KEY", "test-meshy")
    monkeypatch.setenv("SCENON_CONCEPT_HTTP_URL", "https://fallback.example/concept")
    provider = _hero_provider(
        "meshy", None, None, None, ("RedSculpture",), 0,
        concept_name="openai",
    )
    assert provider.provider_id == "openai+meshy"
    assert provider.concept_provider.model_version == "gpt-image-2.6-flare"
    assert provider.supports_brief is True
    with pytest.raises(ValueError, match="--hero-provider"):
        _hero_provider("none", None, None, None, ("RedSculpture",), 0, concept_name="openai")
    with pytest.raises(ValueError, match="--concept-endpoint"):
        _hero_provider("meshy", None, None, None, ("RedSculpture",), 0,
                       concept_name="openai", concept_endpoint="https://example.com")
    for empty in ("", "   "):
        with pytest.raises(ValueError, match="nonempty"):
            _hero_provider("meshy", None, None, None, ("RedSculpture",), 0,
                           concept_name="http", concept_endpoint=empty)
        with pytest.raises(ValueError, match="nonempty"):
            cp.build_concept_provider("http", endpoint=empty)


def test_theme_hero_brief_cleans_unknown_and_supports_single_view():
    plain = theme_hero_brief("unknown", "genshin", None, uid="RedSculpture")
    assert "unknown" not in plain.lower() and "red sculpture" in plain.lower()
    single = theme_hero_brief("unknown", "genshin", None, uid="RedSculpture", single_view=True)
    assert "single centered isolated three-quarter view" in single
    assert "multiview sheet" not in single


def test_select_focal_uids_word_aware_exclusions(tmp_path, monkeypatch):
    def box_inst(uid, size):
        m = tm.creation.box(size)
        return SimpleNamespace(
            uid=uid, collision=True, transform=np.eye(4), mesh_transform=np.eye(4),
            world_mesh=lambda mesh=m: mesh.copy(),
        )

    scene = Scene({
        "WhiteFacade": box_inst("WhiteFacade", [8.0, 4.0, 0.5]),
        "GreenTreeGroup": box_inst("GreenTreeGroup", [4.0, 5.0, 4.0]),
        "TREE_01": box_inst("TREE_01", [3.0, 4.0, 3.0]),
        "GATE_01": box_inst("GATE_01", [2.5, 2.2, 0.3]),
        "ConcretePlinth": box_inst("ConcretePlinth", [2.5, 0.2, 2.5]),
        "RedSculpture": box_inst("RedSculpture", [1.3, 1.5, 1.1]),
        "StreetLamp": box_inst("StreetLamp", [0.8, 2.0, 0.8]),
        "AgateVase": box_inst("AgateVase", [0.7, 1.0, 0.7]),
    })
    binding = {
        "style": "genshin",
        "objects": [
            {"uid": uid, "role": "editable", "lifted_anchors": [{"frame": 0, "pixel": [10, 10]}]}
            for uid in scene.instances
        ],
    }
    obs = {"capture_dir": str(tmp_path)}
    monkeypatch.setattr(assets, "Capture", lambda *a, **kw: SimpleNamespace(frames=[{}]))
    monkeypatch.setattr(assets, "_has_local_fit", lambda *a, **kw: False)
    monkeypatch.setattr(assets, "_crop", lambda *a, **kw: b"png")
    # StreetLamp ("tree" substring) and AgateVase ("gate" substring) must NOT be excluded!
    selected = assets.select_focal_uids(binding, scene, obs, 5, hero_library=tmp_path / "none")
    assert selected == ["RedSculpture", "StreetLamp", "AgateVase"]


def test_fit_asset_uniform_fallback_strict_containment_and_validation(monkeypatch):
    box = tm.creation.box([1.35, 1.43, 1.90])
    pts = box.triangles.reshape(-1, 3).astype(np.float32)
    fake_extras = {"up": "+Y", "front": "-Z", "units": "m"}
    monkeypatch.setattr(hero, "_decode", lambda raw: ([({"POSITION": pts}, {}, {"albedo": b"x"})], fake_extras))

    target = [1.21, 1.43, 0.99]
    with pytest.raises(ValueError, match="10%"):
        hero.fit_asset(b"glb", target)
    fit_h = hero.fit_asset(b"glb", target, allow_uniform_fallback=True, contain_only=False)
    assert fit_h["axis_correction"] == [1.0, 1.0, 1.0]
    assert fit_h["span_xyz"][1] == pytest.approx(1.43, rel=1e-5)
    fit_c = hero.fit_asset(b"glb", target, allow_uniform_fallback=True, contain_only=True)
    assert fit_c["axis_correction"] == [1.0, 1.0, 1.0]
    assert all(a <= b + 1e-6 for a, b in zip(fit_c["span_xyz"], target))

    # M6: contain_only=True must guarantee strict containment (zero IEEE-754 overshoot, e.g. float32 0.31 -> 0.81)!
    cube = tm.creation.box([1.0, 1.0, 1.0]).triangles.reshape(-1, 3).astype(np.float32)
    monkeypatch.setattr(hero, "_decode", lambda raw: ([({"POSITION": cube}, {}, {"albedo": b"x"})], fake_extras))
    fit_cube_c = hero.fit_asset(b"cube", [1.0, 1.0, 1.4], allow_uniform_fallback=True, contain_only=True)
    assert all(a <= b for a, b in zip(fit_cube_c["span_xyz"], [1.0, 1.0, 1.4]))
    assert fit_cube_c["span_xyz"] == pytest.approx([1.0, 1.0, 1.0], abs=1e-6)
    cube_031 = tm.creation.box([0.31, 0.31, 0.31]).triangles.reshape(-1, 3).astype(np.float32)
    monkeypatch.setattr(hero, "_decode", lambda raw: ([({"POSITION": cube_031}, {}, {"albedo": b"x"})], fake_extras))
    fit_081 = hero.fit_asset(b"cube_031", [0.81, 0.81, 0.81], allow_uniform_fallback=True, contain_only=True)
    assert all(a <= 0.81 for a in fit_081["span_xyz"])

    # m3: Invalid inputs (NaN target, string target, non-finite/bool offset) must fail closed.
    with pytest.raises(ValueError):
        hero.cardinal_fronts(b"cube", [1.0, float("nan"), 1.0])
    with pytest.raises(ValueError):
        hero.fit_asset(b"cube", ["1.0", "1.0", "1.0"])
    with pytest.raises(ValueError):
        hero.fit_asset(b"cube", [1.0, 1.0, 1.0], offset=[float("inf"), 0.0, 0.0])
    with pytest.raises(ValueError):
        hero.fit_asset(b"cube", [1.0, 1.0, 1.0], offset=[True, 0.0, 0.0])

    # Extreme 3x distorted asset must still be rejected even with allow_uniform_fallback=True.
    wide = tm.creation.box([3.6, 1.0, 1.0]).triangles.reshape(-1, 3).astype(np.float32)
    monkeypatch.setattr(hero, "_decode", lambda raw: ([({"POSITION": wide}, {}, {"albedo": b"x"})], fake_extras))
    with pytest.raises(ValueError, match="10%"):
        hero.fit_asset(b"wide", [1.0, 1.0, 1.0], allow_uniform_fallback=True)


def test_fit_asset_level_base_closed_com_and_cardinal_fronts():
    # M5 & m4: Tilted watertight heavy body + thin projecting panel (surface centroid outside base,
    # physical volume COM strictly inside base!).
    angle = np.radians(4.0)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    body = tm.creation.box([1.0, 1.4, 1.8])
    fin = tm.creation.box([2.2, 0.02, 1.8])
    fin.apply_translation([1.6, 0.5, 0.0])
    # Single watertight body tilted by 4 deg around X (base tilted along Z!)
    tilted_box = body.copy()
    tilted_box.apply_transform(np.block([[rot, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
    raw_tilted = _minimal_glb_bytes(tilted_box)

    # Check actual tilt recovery along the rotated axis (fails if _stable_up is a no-op!)
    fit_lv = hero.fit_asset(raw_tilted, [1.8, 1.4, 1.0], allow_uniform_fallback=True,
                            level_base=True, front_override="+X")
    basis = np.asarray(fit_lv["basis"])
    assert abs(basis[1][2] - np.sin(angle)) < 0.015
    assert abs(basis[1][1] - np.cos(angle)) < 0.015
    fronts = hero.cardinal_fronts(raw_tilted, [1.8, 1.4, 1.0], level_base=True)
    assert fronts[0] in ("+X", "-X") and set(fronts) == {"+X", "-X", "+Z", "-Z"}

    # Watertight asymmetric COM (heavy block + light thin wing) uses volume COM, not surface centroid!
    asym = tm.util.concatenate([body, fin])
    asym.apply_transform(np.block([[rot, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
    u = hero._stable_up(asym.triangles.reshape(-1, 3), np.array([0.0, 1.0, 0.0]))
    assert abs(u[2] - np.sin(angle)) < 0.015

    # Already-level box stays strictly orthogonal with zero tilt.
    raw_flat = _minimal_glb_bytes(body)
    fit_flat = hero.fit_asset(raw_flat, [1.0, 1.4, 1.8], level_base=True)
    assert np.allclose(fit_flat["basis"][1], [0.0, 1.0, 0.0], atol=1e-6)

    # Indexed library entries must reject orientation and containment overrides (fail-closed).
    with pytest.raises(ValueError, match="override"):
        hero.fit_asset(raw_flat, [1.0, 1.4, 1.8], entry={"span_xyz": [1.0, 1.4, 1.8], "front": "-Z"}, level_base=True)
    with pytest.raises(ValueError, match="contain_only"):
        hero.fit_asset(raw_flat, [1.0, 1.4, 1.8], entry={"span_xyz": [1.0, 1.4, 1.8], "front": "-Z"}, contain_only=True)


def test_tangents_and_manifest_enforce_uv_seam_budget_even_without_normal_map(tmp_path):
    # Exact 1% boundary accepted (1/100), 2% rejected (2/100), and empty/invalid rejected!
    def build_tris(n_total, n_deg):
        pos = np.zeros((n_total, 3, 3), dtype=float)
        pos[:, 1, 0] = 1.0
        pos[:, 2, 1] = 1.0
        uv = np.zeros((n_total, 3, 2), dtype=float)
        uv[n_deg:, 1, 0] = 1.0
        uv[n_deg:, 2, 1] = 1.0
        pts = pos.reshape(-1, 3)
        nrm = np.tile([0.0, 0.0, 1.0], (len(pts), 1))
        return pts, nrm, uv.reshape(-1, 2)

    pts1, nrm1, uv1 = build_tris(100, 1)
    with pytest.raises(ValueError, match="Degenerate"):
        construct._tangents(pts1, nrm1, uv1, allow_fallback=False)
    tan1 = construct._tangents(pts1, nrm1, uv1, allow_fallback=True)
    assert np.allclose(np.linalg.norm(tan1[:, :3], axis=1), 1.0, atol=1e-6)
    data1 = {"POSITION": pts1, "NORMAL": nrm1, "TEXCOORD_0": uv1, "TANGENT": tan1}
    textures._check_frame(data1, np.arange(len(pts1)), 0)

    pts2, nrm2, uv2 = build_tris(100, 2)
    with pytest.raises(ValueError, match="Degenerate"):
        construct._tangents(pts2, nrm2, uv2, allow_fallback=True)
    with pytest.raises(ValueError, match="Invalid triangle"):
        construct._tangents(np.empty((0, 3)), np.empty((0, 3)), np.empty((0, 2)))
    # Zero normals or collapsed geometry on a fallback UV seam triangle must still fail!
    nrm_zero = nrm1.copy()
    nrm_zero[0] = 0.0
    with pytest.raises(ValueError, match="zero normal"):
        construct._tangents(pts1, nrm_zero, uv1, allow_fallback=True)
    pts_zero = pts1.copy()
    pts_zero[:3] = 0.0
    with pytest.raises(ValueError, match="Collapsed geometry"):
        construct._tangents(pts_zero, nrm1, uv1, allow_fallback=True)

    # M1: Albedo-only GLB with 100% collapsed UVs MUST be rejected during export AND texture_manifest!
    bad_glb = _minimal_glb_bytes(tm.creation.box([1.0, 1.0, 1.0]), uv_collapsed=True)
    binding = {"style": "genshin", "objects": [{"uid": "Prop", "role": "editable"}]}
    spec = {"groups": [{"uid": "Prop", "at": [0, 0.5, 0], "yaw": 0,
                        "parts": [{"op": "box", "at": [0, 0, 0], "size": [1, 1, 1], "color": "cc3333", "family": "metal"}]}]}
    plan_data = assets.procedural_plan(binding, spec).data
    norm = hero.fit_asset(bad_glb, [1.0, 1.0, 1.0], offset=[0.0, -0.5, 0.0], allow_uniform_fallback=True)
    plan_data["assets"]["Prop"].update(route=assets.CLOUD, asset_id="0" * 64, normalization=norm,
                                       source_sha256=sha256(bad_glb).hexdigest())
    plan = hero.AssetPlan.freeze(plan_data, {"Prop": bad_glb})
    with pytest.raises(ValueError, match="Degenerate"):
        compile_spec(spec, tmp_path / "bad_uv", binding, "genshin", asset_plan=plan)

    # Verify World.put export rejects valid normal UV0 with collapsed secondary albedo UV1!
    w_bad = construct.World(style="genshin")
    box_m = tm.creation.box([1.0, 1.0, 1.0])
    good_uv1 = np.stack([box_m.vertices[:, 0] + box_m.vertices[:, 2] * 0.3,
                         box_m.vertices[:, 1] + box_m.vertices[:, 2] * 0.7], axis=1)
    bad_uv1 = np.zeros((len(box_m.vertices), 2), dtype=float)
    with w_bad.group("PropUV1", at=[0, 0.5, 0]):
        w_bad.put(box_m, "cc3333", "metal", uv1=bad_uv1, uv_sets={"albedo": 1, "normal": 0, "orm": 0})
    with pytest.raises(ValueError, match="Degenerate UV"):
        w_bad.save(tmp_path / "bad_uv1")

    # Verify texture_manifest independently rejects collapsed secondary UV1 charts even when UV0 is valid!
    w_ok = construct.World(style="genshin")
    with w_ok.group("PropUV1", at=[0, 0.5, 0]):
        w_ok.put(box_m, "cc3333", "metal", uv1=good_uv1, uv_sets={"albedo": 1, "normal": 0, "orm": 0})
    w_ok.save(tmp_path / "ok_uv1")
    meta_uv1 = assets.read(tmp_path / "ok_uv1" / "world.json")
    assert textures.texture_manifest(tmp_path / "ok_uv1" / "world.glb", meta_uv1)
    doc_m, bin_m = glb.load_glb((tmp_path / "ok_uv1" / "world.glb").read_bytes())
    prim_m = doc_m["meshes"][0]["primitives"][0]
    acc_uv = doc_m["accessors"][prim_m["attributes"]["TEXCOORD_1"]]
    bv_uv = doc_m["bufferViews"][acc_uv["bufferView"]]
    start_uv = bv_uv.get("byteOffset", 0) + acc_uv.get("byteOffset", 0)
    mut_bin = bytearray(bin_m)
    mut_bin[start_uv:start_uv + acc_uv["count"] * 8] = b"\x00" * (acc_uv["count"] * 8)
    bad_export = tmp_path / "tampered_uv1.glb"
    bad_export.write_bytes(glb.encode_glb(doc_m, mut_bin))
    with pytest.raises(ValueError, match="UV derivative"):
        textures.texture_manifest(bad_export, meta_uv1)


def test_replay_asset_plan_rejects_tampered_normalizations(tmp_path):
    angle = np.radians(4.0)
    rot = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(angle), -np.sin(angle)], [0.0, np.sin(angle), np.cos(angle)]])
    tilted = tm.creation.box([1.2, 1.4, 1.9])
    tilted.apply_transform(np.block([[rot, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]]))
    raw = _minimal_glb_bytes(tilted)

    binding = {"style": "genshin", "objects": [{"uid": "Thing", "role": "editable"}]}
    spec = {"groups": [{"uid": "Thing", "at": [0, 0.7, 0], "yaw": 0,
                        "parts": [{"op": "box", "at": [0, 0, 0], "size": [1.9, 1.4, 1.2], "color": "cc3333", "family": "metal"}]}]}
    cache = tmp_path / "hero_cache"
    (cache / "requests").mkdir(parents=True)
    req = {"sanitizer": assets.SANITIZER_VERSION, "crop": sha256(b"crop").hexdigest()}
    key = sha256(assets._canonical(req)).hexdigest()
    hashes = {"crop": req["crop"], "sheet": sha256(b"sheet").hexdigest(), "glb": sha256(raw).hexdigest()}
    (cache / "requests" / key).write_bytes(assets._canonical({"request": req, "hashes": hashes}))
    (cache / hashes["crop"]).write_bytes(b"crop")
    (cache / hashes["sheet"]).write_bytes(b"sheet")
    (cache / hashes["glb"]).write_bytes(raw)

    base = assets.procedural_plan(binding, spec).data
    base["binding_sha256"] = sha256(assets._canonical(binding)).hexdigest()
    norm = hero.fit_asset(raw, [1.9, 1.4, 1.2], offset=[0.0, -0.7, 0.0],
                          allow_uniform_fallback=True, level_base=True, front_override="+X")
    base["assets"]["Thing"].update(
        route=assets.CLOUD, asset_id=key, source_sha256=hashes["glb"], cache_hashes=hashes,
        target_span_xyz=[1.9, 1.4, 1.2],
        normalization=dict(norm, level_base=True, front_override="+X"),
    )
    # Valid leveled cloud pin replays cleanly!
    ok = assets.replay_asset_plan(deepcopy(base), spec, binding, source_style="genshin",
                                  target_style="genshin", hero_cache=cache)
    assert ok.sources["Thing"] == raw

    # Contained cloud replacement (unit cube inside [1, 1, 1.4] spec) produced by cloud_fit_candidates
    # replays cleanly against spec even after a second spec-envelope replacement pass!
    cube_raw = _minimal_glb_bytes(tm.creation.box([1.0, 1.0, 1.0]))
    cube_spec = {"groups": [{"uid": "Thing", "at": [0, 0.5, 0], "yaw": 0,
                             "parts": [{"op": "box", "at": [0, 0, 0], "size": [1.0, 1.0, 1.4],
                                        "color": "cc3333", "family": "metal"}]}]}
    cands = list(hero.cloud_fit_candidates(cube_raw, [1.0, 1.0, 1.4], [0.0, -0.5, 0.0]))
    contained = next(c for c in cands if c.get("contain_only") is True)
    assert all(a <= b for a, b in zip(contained["span_xyz"], [1.0, 1.0, 1.4]))
    cube_req = {"sanitizer": assets.SANITIZER_VERSION, "crop": sha256(b"crop_cube").hexdigest()}
    cube_key = sha256(assets._canonical(cube_req)).hexdigest()
    cube_hashes = {"crop": cube_req["crop"], "sheet": sha256(b"sheet_cube").hexdigest(),
                   "glb": sha256(cube_raw).hexdigest()}
    (cache / "requests" / cube_key).write_bytes(assets._canonical({"request": cube_req, "hashes": cube_hashes}))
    (cache / cube_hashes["crop"]).write_bytes(b"crop_cube")
    (cache / cube_hashes["sheet"]).write_bytes(b"sheet_cube")
    (cache / cube_hashes["glb"]).write_bytes(cube_raw)
    cube_plan = assets.procedural_plan(binding, cube_spec).data
    cube_plan["binding_sha256"] = sha256(assets._canonical(binding)).hexdigest()
    cube_plan["assets"]["Thing"].update(
        route=assets.CLOUD, asset_id=cube_key, source_sha256=cube_hashes["glb"], cache_hashes=cube_hashes,
        target_span_xyz=[1.0, 1.0, 1.4], normalization=contained,
    )
    replayed_c = assets.replay_asset_plan(cube_plan, cube_spec, binding, source_style="genshin",
                                          target_style="genshin", hero_cache=cache)
    assert replayed_c.sources["Thing"] == cube_raw

    # Empty spec cannot bypass envelope verification for hero assets!
    with pytest.raises(ValueError, match="spec geometry"):
        assets.replay_asset_plan(deepcopy(base), {}, binding, source_style="genshin",
                                 target_style="genshin", hero_cache=cache)

    # Every adversarial normalization tamper vector MUST fail closed!
    tamper_cases = [
        {"front_override": None},
        {"level_base": False},
        {"contain_only": False},
        {"contain_only": True},  # ineffective on [1.9, 1.4, 1.2] where height fit == contain fit!
        {"offset": [1000.0, 0.0, 0.0]},
        {"uniform_scale": True},
        {"extra_injected": 1},
    ]
    for patch in tamper_cases:
        bad = deepcopy(base)
        bad["assets"]["Thing"]["normalization"].update(patch)
        with pytest.raises(ValueError):
            assets.replay_asset_plan(bad, spec, binding, source_style="genshin",
                                     target_style="genshin", hero_cache=cache)

    # Strict absolute-only envelope check rejects tiny 0.01 drift even at large offset 1000.0 AND string targets!
    large_spec = {"groups": [{"uid": "Thing", "at": [0, 0.7, 0], "yaw": 0,
                              "parts": [{"op": "box", "at": [1000.0, 0, 0], "size": [1.9, 1.4, 1.2],
                                         "color": "cc3333", "family": "metal"}]}]}
    norm_1000 = hero.fit_asset(raw, [1.9, 1.4, 1.2], offset=[1000.01, -0.7, 0.0],
                               allow_uniform_fallback=True, level_base=True, front_override="+X")
    bad_large = deepcopy(base)
    bad_large["assets"]["Thing"]["normalization"] = dict(norm_1000, level_base=True, front_override="+X")
    with pytest.raises(ValueError, match="offset"):
        assets.replay_asset_plan(bad_large, large_spec, binding, source_style="genshin",
                                 target_style="genshin", hero_cache=cache)
    bad_str_target = deepcopy(base)
    bad_str_target["assets"]["Thing"]["target_span_xyz"] = ["1.9", "1.4", "1.2"]
    with pytest.raises(ValueError, match="scalar"):
        assets.replay_asset_plan(bad_str_target, spec, binding, source_style="genshin",
                                 target_style="genshin", hero_cache=cache)
    # Recomputing valid norm for tampered target [1.95, 1.4, 1.2] must still fail spec target check!
    norm_t = hero.fit_asset(raw, [1.95, 1.4, 1.2], offset=[0.0, -0.7, 0.0],
                            allow_uniform_fallback=True, level_base=True, front_override="+X")
    bad_target = deepcopy(base)
    bad_target["assets"]["Thing"]["target_span_xyz"] = [1.95, 1.4, 1.2]
    bad_target["assets"]["Thing"]["normalization"] = dict(norm_t, level_base=True, front_override="+X")
    with pytest.raises(ValueError, match="target_span_xyz"):
        assets.replay_asset_plan(bad_target, spec, binding, source_style="genshin",
                                 target_style="genshin", hero_cache=cache)


def test_c2_satin_painted_metal_shader_preserves_v3_handpainted_parity():
    # Historical v3 handpainted pack stays byte-immutable (VERSION == 3) while
    # genshin_stylized.gdshader applies dielectric satin lacquer strictly to vivid painted metal.
    from pathlib import Path

    assert handpainted.VERSION == 3
    shader = (Path(__file__).resolve().parents[1] / "delivery/templates/genshin_stylized.gdshader").read_text()
    assert "bool brass_hue = base_tint.r >= base_tint.g && base_tint.g > base_tint.b && base_tint.g > 0.20 * base_tint.r;" in shader
    assert "float paint_coat = (family == 3 && !brass_hue) ? smoothstep(0.84, 0.95, paint_sat) : 0.0;" in shader
    assert "mapped.xy *= normal_scale * mix(1.0, 0.30, paint_coat);" in shader
    assert "metalness = mix(metalness, metalness * 0.35, paint_coat);" in shader

    # Verify all bare brasses (#e5be6f, #ffbe58, #d4a24c) and iron stay untouched (paint_coat == 0),
    # while vivid painted steel (#c82820, #1e50c8) gets full satin coat!
    def paint_coat(hex_rgb: str) -> float:
        srgb = np.array([int(hex_rgb[i:i + 2], 16) / 255.0 for i in (0, 2, 4)])
        lin = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
        if lin[0] >= lin[1] > lin[2] and lin[1] > 0.20 * lin[0]:
            return 0.0
        sat = (lin.max() - lin.min()) / max(float(lin.max()), 0.001)
        t = float(np.clip((sat - 0.84) / (0.95 - 0.84), 0.0, 1.0))
        return t * t * (3.0 - 2.0 * t)

    assert paint_coat("ffbe58") == 0.0  # Showcase brass stays classic brushed brass
    assert paint_coat("e5be6f") == 0.0  # Ghibli brass stays classic brushed brass
    assert paint_coat("d4a24c") == 0.0  # Tavern brass stays classic brushed brass
    assert paint_coat("505050") == 0.0  # Dark iron stays untouched
    assert paint_coat("c82820") == 1.0  # Painted crimson steel gets smooth satin clearcoat
    assert paint_coat("1e50c8") == 1.0  # Painted cobalt steel gets smooth satin clearcoat
