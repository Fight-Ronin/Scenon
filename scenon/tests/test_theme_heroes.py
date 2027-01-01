"""Theme-specific silhouettes, offline replay and real command/Godot integration."""
from base64 import b64decode
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import shlex
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import trimesh as tm

from scenon.adapters import hero_providers as hp
from scenon.cli import main
from scenon.core.executables import godot_executable
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.core.style_spec import load_style_spec
from scenon.create import assets, theme_heroes
from scenon.create.frame import calibration_sha256
from scenon.create.hero_concept import verified_capture
from scenon.create.restyle import restyle_world
from scenon.create.theme_heroes import (render_mesh_concept, restyle_hero_plan, select_theme_focal_uids,
                                         theme_hero_brief)
from scenon.creation.hero import fit_asset
from scenon.creation.hero_sanitize import sanitize_generated_glb
from scenon.creation.observe import Capture
from scenon.creation.restyle import active_theme_pack, assert_geometry_preserved
from scenon.delivery import build
from scenon.tests.test_create import _make_synthetic_capture
from scenon.tests.test_hero_assets import CHAIR, Provider, _box, _compile, _resolve, room
from scenon.tests.test_restyle import _verified

UID = "DiningChair"
STOCK = {
    "genshin": ("Original hand-painted chair, isolated multiview sheet. "
                "Textured static GLB in metres. Declare asset.extras up +Y and front -Z."),
    "endfield": ("Original industrial sci-fi hard-surface chair, isolated multiview sheet. "
                 "Clean chamfered panels, dark anodized frame, matte PBR, textured static GLB in metres. "
                 "Declare asset.extras up +Y and front -Z."),
}


def test_brief_identity_and_bounds():
    for style, expected in STOCK.items():
        assert theme_hero_brief("chair", style, None, uid=UID) == expected
    briefs = set()
    for key in ("cyberpunk", "medieval_tavern", "ghibli_meadow"):
        theme = load_style_spec(key)
        brief = theme_hero_brief("chair", theme.base_style, theme, uid=UID)
        assert brief == theme_hero_brief("chair", theme.base_style, theme, uid=UID)
        assert all(token in brief for token in (key, theme.label, theme.description, theme.guidance, *theme.palette,
                                                "dining chair", "textured static PBR GLB in metres", "up +Y", "front -Z"))
        assert brief.isprintable() and len(brief) <= 1200
        briefs.add(brief)
        noisy = replace(theme, label="L\r\x00\u202e", description="a" * 500, guidance="b\n" * 5000)
        brief = theme_hero_brief("chair\x00" * 500, theme.base_style, noisy, uid="a" * 5000)
        assert brief.isprintable() and len(brief) <= 1200 and "front -Z" in brief
    assert len(briefs) == 3


def test_mesh_concept_png():
    mesh = tm.creation.box([1, 1.5, .8])
    raw = render_mesh_concept(mesh)
    assert raw == render_mesh_concept(mesh) and len(raw) <= hp.MAX_BYTES
    with Image.open(BytesIO(hp._normalize_png(raw)), formats=["PNG"]) as image:
        assert image.mode == "RGB" and image.size == (512, 512)
        assert image.getpixel((0, 0)) == (242, 242, 242)
        assert np.asarray(image).std() > 10 and len(image.getcolors(1 << 20)) > 4
    with pytest.raises(ValueError):
        render_mesh_concept(mesh, size=1000000)


def test_focal_volume_locks_and_local_fit():
    scene = Scene()
    objects = []
    for name, span in [("Floor", [10, 1, 10]), ("Locked", [4]*3), ("Static", [4]*3),
                       ("B", [2]*3), ("A", [2]*3), (UID, CHAIR["span_xyz"]), ("Tiny", [.1]*3)]:
        scene.add_world(name, None, np.eye(4), tm.creation.box(span), {})
        objects.append(dict(uid=name, role="static" if name == "Static" else "editable"))
    binding = dict(style="genshin", objects=objects + [dict(uid="Missing")])
    def select(n, **options):
        return select_theme_focal_uids(binding, scene, {}, n, locked=("Locked",), **options)
    assert select(0) == select(-1) == []
    assert select(1) == ["A"]
    assert select(50) == ["A", "B", "Tiny"]
    assert select(4, replace_library=True) == ["A", "B", UID, "Tiny"]
    for i in range(20):
        name = f"Extra{i}"
        binding["objects"].append(dict(uid=name))
        scene.add_world(name, None, np.eye(4), tm.creation.box(), {})
    assert len(select(100, replace_library=True)) == 12


class BriefProvider(Provider):
    supports_brief = True

    def __init__(self):
        super().__init__((assets.BUNDLED/CHAIR["file"]).read_bytes())
        self.inputs = []

    def concept(self, crop_png, *, brief, seed):
        self.inputs.append((crop_png, brief))
        self.calls.append("concept")
        return crop_png


@pytest.mark.parametrize("themed", [False, True])
def test_missing_digest_uses_only_mesh_concept(room, tmp_path, themed):
    _, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path/"cap", n_frames=1))
    obj = binding["objects"][0]
    assert assets._crop(obj, obs)
    provider = BriefProvider()
    mesh = tm.creation.box(CHAIR["span_xyz"])
    theme = load_style_spec("medieval_tavern") if themed else None
    args = (tmp_path, obj, "chair", obs, provider, set(), None, "genshin")
    if themed:
        with pytest.raises(ValueError, match="Unverified capture"):
            assets._cloud(*args, theme=theme)
    _, decision, (_, request) = assets._cloud(*args, theme=theme, fallback_mesh=mesh)
    assert decision["crop_source"] == request["crop_source"] == "canonical_mesh"
    assert [png for png, _ in provider.inputs] == [render_mesh_concept(mesh)]


def test_invalid_digest_cannot_use_live_capture(room, tmp_path):
    _, binding, obs = room
    cap = _make_synthetic_capture(tmp_path/"cap", n_frames=1)
    live = Capture(cap, load_sparse=False)
    provider = BriefProvider()
    for digest in ("", None, calibration_sha256(live).encode()):
        obs.update(capture_dir=str(cap), calibration_sha256=digest)
        for options in ({}, {"verified": live}):
            with pytest.raises(ValueError, match="Unverified capture"):
                assets._cloud(tmp_path, binding["objects"][0], "chair", obs, provider, set(), None, "genshin",
                              **options)
    assert not provider.inputs


def test_cloud_uses_verified_bytes_after_raster_replacement(room, tmp_path):
    _, binding, obs = room
    cap = _make_synthetic_capture(tmp_path/"cap", n_frames=1)
    capture = Capture(cap, load_sparse=False)
    rgb = capture.raster_path(0, "file_path")
    size = tuple(capture.sizes[0])
    Image.new("RGB", size, "lime").save(rgb, "PNG")
    obs.update(capture_dir=str(cap), calibration_sha256=calibration_sha256(capture))
    verified = verified_capture(obs)
    assert verified is not None
    with pytest.raises(TypeError):
        verified.frames[0]["w"] = 0
    with pytest.raises(ValueError):
        verified.K[0, 0, 0] = 0
    capture.raster_path(0, "depth_file_path").write_bytes(b"changed depth")
    assert verified_capture(obs) is None
    Image.new("RGB", size, "magenta").save(rgb, "PNG")
    assert calibration_sha256(verified) == obs["calibration_sha256"]
    provider = BriefProvider()
    frames = set()
    assets._cloud(tmp_path, binding["objects"][0], "chair", obs, provider, frames, None, "genshin",
                  verified=verified)
    assert frames == {0}
    (png, _), = provider.inputs
    with Image.open(BytesIO(png)) as crop:
        assert crop.getcolors() == [(crop.width * crop.height, (0, 255, 0))]


@pytest.mark.parametrize("target", ["genshin", "endfield", "toon", "ink"])
def test_double_offline_cloud_replay(room, tmp_path, target):
    spec, binding, obs = room
    cap = _make_synthetic_capture(tmp_path/"cap", n_frames=1)
    obs.update(capture_dir=str(cap), calibration_sha256=calibration_sha256(Capture(cap, load_sparse=False)))
    theme = load_style_spec("medieval_tavern")
    generated = _resolve(room, tmp_path, hero_provider=BriefProvider(), cloud_uids=[UID], theme=theme)
    pin = generated.data["assets"][UID]
    assert pin["route"] == assets.CLOUD
    expected = sha256(assets._canonical(dict(binding, style=target))).hexdigest()
    replay = generated
    for source in ("genshin", target):
        replay = assets.replay_asset_plan(replay.data, spec, binding, source_style=source, target_style=target,
                                          hero_cache=tmp_path/"hero_cache")
        data = replay.data
        assert data["style"] == target and data["binding_sha256"] == expected
        assert data["theme_id"] == theme.id and data["style_spec_sha256"] == theme.spec_sha256
        assert replay.sources == generated.sources and data["provider_crop_frames"] == [0]
        for key in ("asset_id", "route", "cache_hashes", "source_sha256", "normalization", "provider_crop_frames"):
            assert data["assets"][UID][key] == pin[key]


def test_capture_keys_and_offline_replay(room, tmp_path):
    spec, binding, obs = room
    obs["capture_dir"] = str(_make_synthetic_capture(tmp_path/"cap"))
    obs["calibration_sha256"] = calibration_sha256(Capture(obs["capture_dir"], load_sparse=False))
    provider = BriefProvider()
    seen = set()
    for theme in (None, load_style_spec("cyberpunk"), load_style_spec("medieval_tavern")):
        plan = _resolve(room, tmp_path, hero_provider=provider, cloud_uids=[UID], theme=theme)
        row = plan.data["assets"][UID]
        assert row["route"] == assets.CLOUD
        assert row["provider_crop_frames"] == [0]
        key = row["asset_id"]
        request = read(tmp_path/"hero_cache/requests"/key)["request"]
        assert "crop_source" not in request and key not in seen
        seen.add(key)
        if theme:
            assert request["theme_id"] == theme.id and request["theme_sha256"] == theme.spec_sha256
            assert plan.data["theme_id"] == theme.id and plan.data["style_spec_sha256"] == theme.spec_sha256
        else:
            expected = {"class": "chair", "crop": row["cache_hashes"]["crop"], "style": "genshin",
                        "brief": STOCK["genshin"], "seed": 8502, "provider": "offline", "model": "1",
                        "recipe": 1, "sanitizer": assets.SANITIZER_VERSION, "materials": plan.data["material_version"]}
            assert key == sha256(assets._canonical(expected)).hexdigest()
        replay = plan
        for _ in range(2):
            replay = assets.replay_asset_plan(replay.data, spec, binding, source_style="genshin", target_style="genshin",
                                              hero_cache=tmp_path/"hero_cache")
            assert replay.sources == plan.sources
            assert replay.data["binding_sha256"] == plan.data["binding_sha256"]
            assert replay.data["assets"][UID] == row
            assert replay.data["provider_crop_frames"] == [0]
            if theme:
                assert replay.data["theme_id"] == theme.id
                assert replay.data["style_spec_sha256"] == theme.spec_sha256
    assert provider.calls == ["concept", "3d"] * 3


@pytest.mark.parametrize("first,second", [("medieval_tavern", "ghibli_meadow"), ("medieval_tavern", None),
                                          (None, "ghibli_meadow")])
def test_resume_isolates_theme_pins(room, tmp_path, first, second):
    cap = _make_synthetic_capture(tmp_path/"cap")
    room[2].update(capture_dir=str(cap), calibration_sha256=calibration_sha256(Capture(cap, load_sparse=False)))
    theme = load_style_spec(first) if first else None
    plan = _resolve(room, tmp_path, theme=theme, hero_provider=BriefProvider(), cloud_uids=[UID])
    assert plan.data["assets"][UID]["route"] == assets.CLOUD
    same = _resolve(room, tmp_path, theme=theme, resume=True, hero_provider=None)
    assert same.document == plan.document
    target = load_style_spec(second) if second else None
    resumed = _resolve(room, tmp_path, theme=target, resume=True, hero_provider=None)
    assert resumed.data["assets"][UID]["route"] == assets.LOCAL
    assert resumed.data["provider_crop_frames"] == []
    assert resumed.data.get("theme_id") == second
    assert not any(row["route"] == assets.CLOUD for row in resumed.data["assets"].values())
    if first and second:
        # An explicit offline restyle still reuses the verified source silhouette.
        with active_theme_pack(target):
            replay = assets.replay_asset_plan(plan.data, room[0], room[1], source_style="genshin",
                                              target_style="genshin", hero_cache=tmp_path/"hero_cache")
        assert replay.sources == plan.sources
        assert replay.data["theme_id"] == second and replay.data["style_spec_sha256"] == target.spec_sha256


def _chair_glb(*, rails=1, width=1):
    """Generate a UV-textured chair with a different back profile from the library model."""
    def plank(size, at):
        return tm.creation.box(size).apply_translation(at)
    parts = [plank([1, .08, 1], [0, .46, 0])]
    for x in (-.44, .44):
        for z, h in ((-.44, .42), (.44, 1.)):
            parts.append(plank([.12, h, .12], [x, h / 2, z]))
    for i in range(rails):
        parts.append(plank([.76, .09, .1], [0, .94 - i * .15, .44]))
    mesh = tm.util.concatenate(parts)
    mesh.apply_scale(np.array(CHAIR["span_xyz"]) * [width, 1, 1])
    mesh.unmerge_vertices()
    uv = np.tile([[0, 0], [1, 0], [0, 1]], (len(mesh.faces), 1))
    mesh.visual = tm.visual.TextureVisuals(uv=uv, image=Image.new("RGB", (32, 32), "#ae743b"))
    return mesh.export(file_type="glb")


def _checkpoint(room, work):
    spec, binding, obs = room
    plan = _resolve(room, work)
    assert plan.data["assets"][UID]["route"] == assets.LOCAL
    _compile(room, work, plan)
    for name, doc in zip(("stage1_observation", "stage2_binding", "stage3_spec"), (obs, binding, spec)):
        write(work/(name+".json"), doc)
    return plan


def test_tampered_rgb_uses_only_mesh_concept(room, tmp_path, monkeypatch):
    spec, binding, obs = room
    cap = _make_synthetic_capture(tmp_path/"cap")
    capture = Capture(cap, load_sparse=False)
    obs.update(capture_dir=str(cap), calibration_sha256=calibration_sha256(capture))
    work = tmp_path/"work"
    source = _checkpoint(room, work)
    ref = work/"creation_build"
    mesh = Scene.load(ref).instances[UID].world_mesh()
    path = work/"stage1_observation.json"
    original = path.read_bytes()
    assert assets._crop(binding["objects"][0], obs)
    Image.new("RGB", tuple(capture.sizes[0]), "magenta").save(capture.raster_path(0, "file_path"))
    monkeypatch.setattr(assets, "_crop", lambda *a, **kw: pytest.fail("attempted to crop changed RGB"))
    provider = BriefProvider()
    theme = load_style_spec("medieval_tavern")
    with pytest.raises(ValueError, match="Unverified capture"):
        assets._cloud(work/"hero_cache", binding["objects"][0], "chair", read(path), provider, set(), None, "genshin")
    opts = dict(source_style="genshin", target_style="genshin")
    plan = restyle_hero_plan(source.data, spec, ref, read(path), binding, work, theme=theme,
                             hero_provider=provider, cloud_uids=[UID], **opts)
    assert path.read_bytes() == original
    assert provider.inputs == [(render_mesh_concept(mesh), theme_hero_brief("chair", "genshin", theme, uid=UID))]
    row = plan.data["assets"][UID]
    assert row["route"] == assets.CLOUD and row["provider_crop_frames"] == []
    request = read(work/"hero_cache/requests"/row["asset_id"])["request"]
    assert row["crop_source"] == request["crop_source"] == "canonical_mesh"
    replay = restyle_hero_plan(plan.data, spec, ref, read(path), binding, work, hero_cache=None, **opts)
    assert replay.sources == plan.sources and replay.data["assets"][UID] == row
    second = assets.replay_asset_plan(replay.data, spec, binding, hero_cache=work/"hero_cache", **opts)
    assert second.document == replay.document and second.sources == plan.sources


@pytest.mark.parametrize("provider", [hp.TripoHeroProvider(api_key="offline"), hp.MeshyHeroProvider(api_key="offline"),
                                      hp.HttpHeroProvider("http://localhost/model"), object()])
def test_themed_restyle_requires_brief_support(room, tmp_path, provider):
    spec, binding, obs = room
    theme = load_style_spec("medieval_tavern")
    name = getattr(provider, "provider_id", type(provider).__name__)
    message = f"Provider {name!r} is reconstruction-only and does not accept a theme brief"
    with pytest.raises(ValueError, match=message):
        restyle_hero_plan(None, spec, tmp_path, obs, binding, tmp_path, source_style="genshin", target_style="genshin",
                          theme=theme, hero_provider=provider, cloud_uids=[UID])
    with pytest.raises(ValueError, match=message):
        restyle_world(tmp_path/"in", tmp_path/"out", style_spec=theme.id, hero_provider=provider, cloud_uids=[UID])


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    if sys.platform == "darwin" and Path("/etc/ssl/cert.pem").is_file():
        # Sandboxed headless processes can use the system PEM without Keychain access.
        launch = build.launch

        def with_system_ca(engine, game, *args, **kwargs):
            override = game / "override.cfg"
            override.write_text('[network]\ntls/certificate_bundle_override="/etc/ssl/cert.pem"\n')
            try:
                return launch(engine, game, *args, **kwargs)
            finally:
                override.unlink()

        monkeypatch.setattr(build, "launch", with_system_ca)
    try:
        return godot_executable(None)
    except ValueError as exc:
        pytest.skip(str(exc))


@pytest.fixture
def generator(tmp_path):
    script = tmp_path/"chair generator.py"
    script.write_text("""
from pathlib import Path
import os, shutil, struct
root = Path(__file__).parent
brief = os.environ["SCENON_HERO_BRIEF"]
png = Path(os.environ["SCENON_HERO_INPUT"]).read_bytes()
assert struct.unpack(">II", png[16:24]) == (512, 512)
with (root/"calls").open("a") as log:
    print(brief, file=log)
shutil.copyfile(root/("steel.glb" if "cyberpunk" in brief else "oak.glb"), os.environ["SCENON_HERO_OUTPUT"])
""")
    (tmp_path/"steel.glb").write_bytes(_chair_glb(rails=2))
    (tmp_path/"oak.glb").write_bytes(_chair_glb())
    return [sys.executable, "-B", str(script)]


@pytest.mark.parametrize("kind", ["command", "http"])
def test_provider_receives_each_theme_brief(room, tmp_path, generator, monkeypatch, kind):
    spec, binding, obs = room
    ref = _compile(room, tmp_path, assets.procedural_plan(binding, spec))
    briefs = []
    if kind == "command":
        provider = hp.CommandHeroProvider(generator)
    else:
        provider = hp.HttpHeroProvider("http://localhost/model", concept_url="http://localhost/concept")

        def request(url, data, **kwargs):
            if url == provider.concept_url:
                briefs.append(data["brief"])
                return b64decode(data["image_png_b64"]), None
            assert url == provider.endpoint_url
            return (tmp_path/"oak.glb").read_bytes(), None

        monkeypatch.setattr(provider, "_request", request)
    expected = []
    for name in ("medieval_tavern", "ghibli_meadow"):
        theme = load_style_spec(name)
        expected.append(theme_hero_brief("chair", "genshin", theme, uid=UID))
        plan = restyle_hero_plan(None, spec, ref, obs, binding, tmp_path, source_style="genshin", target_style="genshin",
                                 theme=theme, hero_provider=provider, cloud_uids=[UID])
        assert plan.data["replaced_uids"] == [UID]
    if kind == "command":
        briefs = (tmp_path/"calls").read_text().splitlines()
    assert briefs == expected and briefs[0] != briefs[1]


def test_command_restyle_cache_and_offline(room, tmp_path, engine, generator, monkeypatch):
    work = tmp_path/"work"
    _checkpoint(room, work)
    before = Scene.load(work/"creation_build")
    calls = tmp_path/"calls"
    run = subprocess.run

    def observed(cmd, *args, **kwargs):
        if cmd == generator:
            assert kwargs["shell"] is False
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", observed)
    opts = dict(godot=engine, cloud_heroes=1, replace_library_heroes=True,
                hero_provider="command", hero_command=shlex.join(generator))
    keys = []
    for i, theme in enumerate(("cyberpunk", "cyberpunk", "medieval_tavern")):
        dest = tmp_path/f"out{i}"
        result = restyle_world(work, dest, style_spec=theme, **opts)
        _verified(result["delivery"])
        assert result["hero_routes"] == {assets.CLOUD: 1, assets.LOCAL: 0, assets.FALLBACK: 0, "replaced_uids": [UID]}
        assert not result["geometry_preserved"] and result["route_preserved"]
        plan = read(dest/"Source/restyle_asset_plan.json")
        assert plan["theme_id"] == theme and plan["theme_sha256"] == load_style_spec(theme).spec_sha256
        row = plan["assets"][UID]
        keys.append(row["asset_id"])
        meta = read(work/"hero_cache/requests"/keys[-1])["request"]
        assert meta["crop_source"] == "canonical_mesh" and meta["theme_id"] == theme
        raw = (tmp_path/("steel.glb" if theme == "cyberpunk" else "oak.glb")).read_bytes()
        clean = sanitize_generated_glb(raw)
        assert sha256(clean).hexdigest() == row["source_sha256"]
        fit = fit_asset(clean, row["target_span_xyz"], offset=row["normalization"]["offset"])
        assert fit == row["normalization"]
        after = Scene.load(dest/"Source")
        assert after.triangles != before.triangles
        assert len(calls.read_text().splitlines()) == (1 if i < 2 else 2)
    assert keys[0] == keys[1] != keys[2]
    first, second = calls.read_text().splitlines()
    assert "cyberpunk" in first and "medieval_tavern" in second
    monkeypatch.setattr(assets, "_cloud", lambda *a, **kw: pytest.fail("unexpected generation"))
    result = restyle_world(work, tmp_path/"offline", style_spec="medieval_tavern", godot=engine)
    assert "hero_routes" not in result and result["geometry_preserved"]
    assert not (tmp_path/"offline/Source/restyle_asset_plan.json").exists()
    assert_geometry_preserved(before, Scene.load(tmp_path/"offline/Source"))


@pytest.mark.parametrize("defect", ["malformed", "oversize", "aspect"])
def test_bad_command_keeps_verified_library(room, tmp_path, engine, generator, defect):
    work, dest = tmp_path/"work", tmp_path/"out"
    source = _checkpoint(room, work)
    model = tmp_path/"oak.glb"
    if defect == "oversize":
        with model.open("wb") as stream:
            stream.truncate(hp.MAX_BYTES + 1)
    elif defect == "aspect":
        model.write_bytes(_chair_glb(width=3))
        with pytest.raises(ValueError, match="10%"):
            fit_asset(sanitize_generated_glb(model.read_bytes()), CHAIR["span_xyz"])
    else:
        model.write_bytes(b"glTF" + bytes([2, 0, 0, 0, 16, 0, 0, 0]) + b"oops")
    provider = hp.CommandHeroProvider(generator)
    result = restyle_world(work, dest, godot=engine, style_spec="ghibli_meadow", hero_provider=provider,
                           cloud_uids=[UID])
    _verified(result["delivery"])
    assert result["geometry_preserved"] and result["hero_routes"]["replaced_uids"] == []
    plan = read(dest/"Source/restyle_asset_plan.json")
    row = plan["assets"][UID]
    assert row["route"] == assets.LOCAL and row["fallback_reason"] in {"ValueError", "_TooLarge", "RuntimeError"}
    assert row["source_sha256"] == source.data["assets"][UID]["source_sha256"]
    assert_geometry_preserved(Scene.load(work/"creation_build"), Scene.load(dest/"Source"))
    assert (tmp_path/"calls").is_file() and not (work/"hero_cache").exists()


def test_procedural_rejection_no_leaks_or_publication(room, tmp_path, generator, monkeypatch):
    spec, binding, obs = room
    ref = _compile(room, tmp_path, assets.procedural_plan(binding, spec))
    opts = dict(source_style="genshin", target_style="genshin", cloud_uids=[UID])
    args = (None, spec, ref, obs, binding, tmp_path)
    base = restyle_hero_plan(*args, **opts)
    assert base.document == assets.procedural_plan(binding, spec).document

    class Invalid:
        provider_id, model_version = "bad", "0"

        def concept(self, *args, **kwargs):
            raise RuntimeError("private-provider-credential")

    failed = restyle_hero_plan(*args, hero_provider=Invalid(), **opts)
    assert b"credential" not in failed.document
    assert failed.data["assets"][UID]["fallback_reason"] == "RuntimeError"
    assert not failed.sources

    provider = hp.CommandHeroProvider(generator)
    with monkeypatch.context() as patch:
        patch.setattr(theme_heroes, "regression", lambda *args: "new collision")
        failed = restyle_hero_plan(*args, hero_provider=provider, **opts)
        assert failed.data["assets"][UID]["route"] == assets.FALLBACK
        assert failed.data["assets"][UID]["fallback_reason"] == "ValueError"
        assert not failed.sources and not (tmp_path/"hero_cache").exists()
    plan = restyle_hero_plan(*args, hero_provider=provider, **opts)
    assert plan.data["replaced_uids"] == [UID]
    replay = restyle_hero_plan(plan.data, *args[1:], hero_cache=tmp_path/"hero_cache", **opts)
    assert replay.sources == plan.sources
    key = plan.data["assets"][UID]["asset_id"]
    meta = read(tmp_path/"hero_cache/requests"/key)["request"]
    assert meta["crop_source"] == "canonical_mesh" and "theme_id" not in meta
    (tmp_path/"hero_cache"/meta["crop"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Corrupt cache"):
        restyle_hero_plan(plan.data, *args[1:], hero_provider=provider, hero_cache=tmp_path/"hero_cache", **opts)
    assert len((tmp_path/"calls").read_text().splitlines()) == 2


def test_explicit_locked_and_architectural_targets_never_sent(room, tmp_path, monkeypatch):
    spec, binding, obs = room
    binding["objects"][0]["role"] = "locked"
    ref = _compile(room, tmp_path, assets.procedural_plan(binding, spec))
    monkeypatch.setattr(assets, "_cloud", lambda *a, **kw: pytest.fail("sent protected object"))
    plan = restyle_hero_plan(None, spec, ref, obs, binding, tmp_path, source_style="genshin", target_style="genshin",
                             hero_provider=object(), cloud_uids=["Floor", UID], replace_library=True)
    assert not plan.sources and not plan.data["replaced_uids"]


@pytest.mark.parametrize("provider", [None, "", "none"])
@pytest.mark.parametrize("options", [dict(cloud_heroes=1), dict(cloud_uids=[UID]), dict(replace_library_heroes=True)])
def test_provider_opt_in(tmp_path, provider, options):
    with pytest.raises(ValueError, match="--hero-provider"):
        restyle_world(tmp_path/"in", tmp_path/"out", style="genshin", hero_provider=provider, **options)


@pytest.mark.parametrize("limit", [-1, 13, True, .5])
def test_reject_bad_limits(tmp_path, limit):
    with pytest.raises(ValueError, match="--cloud-heroes"):
        restyle_world(tmp_path/"in", tmp_path/"out", style="genshin", cloud_heroes=limit)


def test_cli_forwards_options(tmp_path, monkeypatch):
    seen = {}

    def record(*args, **kwargs):
        seen.update(kwargs)
        return {"review_html": "review"}

    monkeypatch.setattr("scenon.create.restyle.restyle_world", record)
    main(["restyle", str(tmp_path/"in"), str(tmp_path/"out"), "--style-spec", "cyberpunk",
          "--hero-provider", "command", "--hero-command", "generate {brief}", "--cloud-heroes", "2",
          "--cloud-uids", UID, "Sofa", "--replace-library-heroes"])
    assert seen["hero_provider"] == "command" and seen["hero_command"] == "generate {brief}"
    assert seen["hero_endpoint"] is None and seen["cloud_uids"] == [UID, "Sofa"]
    assert seen["cloud_heroes"] == 2 and seen["replace_library_heroes"]


def test_cross_style_retained_local_pin_is_replayable(room, tmp_path):
    spec, binding, obs = room
    binding["style"] = "endfield"
    ref = assets.compile_spec(spec, tmp_path/"draft", binding, "endfield",
                              asset_plan=assets.procedural_plan(binding, spec))
    source = assets.resolve_asset_plan(spec, ref, obs, binding, tmp_path)
    assert source.data["assets"][UID]["asset_id"] == "ef_dining_chair_01"
    offline = assets.replay_asset_plan(source.data, spec, binding, source_style="endfield", target_style="genshin")
    again = assets.replay_asset_plan(offline.data, spec, binding, source_style="genshin", target_style="genshin")
    assert again.document == offline.document and again.sources == source.sources
    accepted = assets.compile_spec(spec, tmp_path, binding, "endfield", asset_plan=source)
    plan = restyle_hero_plan(source.data, spec, accepted, obs, binding, tmp_path, source_style="endfield",
                             target_style="genshin", hero_provider=object(), cloud_heroes=1)
    assert plan.data["replaced_uids"] == []
    assert plan.data["assets"][UID]["library_style"] == "endfield"
    replay = assets.replay_asset_plan(plan.data, spec, binding, source_style="genshin", target_style="genshin")
    assert replay.sources == source.sources


def test_rigid_attachment_rejects_new_shape(room, tmp_path, generator):
    spec, binding, obs = room
    spec["groups"].append(_box("Badge", [1, 1, 0], [.04, .03, .02]))
    binding["objects"].append(dict(uid="Badge", role="editable"))
    binding["relations"].append(dict(kind="attach", parent=UID, child="Badge"))
    ref = _compile(room, tmp_path, assets.procedural_plan(binding, spec))
    plan = restyle_hero_plan(None, spec, ref, obs, binding, tmp_path, source_style="genshin", target_style="genshin",
                             hero_provider=hp.CommandHeroProvider(generator), cloud_uids=[UID])
    assert (tmp_path/"calls").exists()
    assert plan.data["assets"][UID]["route"] == assets.FALLBACK
    assert plan.data["assets"][UID]["fallback_reason"] == "ValueError"
    assert not plan.sources and not (tmp_path/"hero_cache").exists()


def test_verified_capture_streams_full_digest_and_keeps_only_requested_pairs(tmp_path, monkeypatch):
    from scenon.create import hero_concept

    cap = _make_synthetic_capture(tmp_path / "cap", n_frames=5)
    live = Capture(cap, load_sparse=False)
    obs = dict(capture_dir=str(cap), calibration_sha256=calibration_sha256(live))
    snapshot = verified_capture(obs, frames={1, 3})
    assert set(snapshot._rasters) == {1, 3}
    assert calibration_sha256(snapshot) == obs["calibration_sha256"]
    anchors = [dict(frame=1, pixel=[0, 0]), dict(frame=4, pixel=[99999, 0])]
    assert set(verified_capture(obs, objects=[dict(lifted_anchors=anchors)])._rasters) == {1}
    assert len(snapshot.frames) == 5
    for i in (1, 3):
        for key in ("file_path", "depth_file_path"):
            assert snapshot.raster_path(i, key).raw == live.raster_path(i, key).read_bytes()
    with monkeypatch.context() as limits:
        limits.setattr(hero_concept, "MAX_CROP_BYTES", 1)
        assert verified_capture(obs, frames={1}) is None
        assert verified_capture(obs, frames=set()) is not None
        limits.setattr(hero_concept, "MAX_CAPTURE_BYTES", 1)
        assert verified_capture(obs, frames=set()) is None
        limits.setattr(hero_concept, "MAX_CAPTURE_BYTES", 16 << 30)
        limits.setattr(hero_concept, "MAX_FRAME_BYTES", 1)
        assert verified_capture(obs, frames=set()) is None
    live.raster_path(4, "depth_file_path").write_bytes(b"changed unrequested frame")
    assert verified_capture(obs, frames={1, 3}) is None
