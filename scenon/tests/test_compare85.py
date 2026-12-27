"""M3 comparison evidence, using synthetic RGB-D and compiled geometry without Godot."""
import json
import sys
from unittest.mock import Mock
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from scenon.core.glb import digest
from scenon.core.json_io import read, write
from scenon.create import compare85 as ab
from scenon.create.author import compile_anime_spec
from scenon.create.bind import binding_fingerprint
from scenon.create.frame import observe_capture
from scenon.create.refine import r0_fingerprint
from scenon.creation.hero import AssetPlan, fit_asset
from scenon.creation.observe import Capture
from scenon.delivery.config import prepare
from scenon.tests.test_create import _compiled_orbit_scene, _make_synthetic_capture


@pytest.mark.parametrize("labels", [("Original", "8.0 Toon", "8.5A Genshin"), ("8.0 Toon", "8.5A Genshin")])
def test_native_panel_headers_and_every_pixel(labels):
    rng = np.random.default_rng(93)
    columns = [Image.fromarray(rng.integers(0, 256, (97, 173, 3), dtype=np.uint8)) for _ in labels]
    panel = ab._panel(columns)
    assert panel.size == (173 * len(labels), 97 + 36)
    assert np.array_equal(np.asarray(panel)[36:], np.hstack([np.asarray(c) for c in columns]))
    for i, label in enumerate(labels):
        expected = Image.new("RGB", (173, 36), "#17202a")
        ImageDraw.Draw(expected).text((86, 18), label, font=ImageFont.load_default(size=19),
                                      anchor="mm", fill="white")
        assert panel.crop((173*i, 0, 173*(i+1), 36)).tobytes() == expected.tobytes()
    with pytest.raises(ValueError, match="equal-sized"):
        ab._panel([columns[0], Image.new("RGB", (173, 96))])


def test_image_validation_before_labeling(tmp_path):
    path = tmp_path / "00.png"
    im = Image.new("RGB", (90, 70), "red")
    im.save(path)
    with pytest.raises(ValueError, match="Blank"):
        ab._image(path, im.size, {})
    im.putpixel((89, 69), (255, 255, 255))
    im.save(path)
    with pytest.raises(ValueError, match="Expected"):
        ab._image(path, (90, 71), {})
    stats = {}
    assert ab._image(path, im.size, stats).tobytes() == im.tobytes()
    assert .99 < stats["mean_saturation"] < 1 and 75 < stats["mean_luma"] < 78
    path.write_bytes(path.read_bytes()[:50])
    with pytest.raises(OSError):
        ab._image(path, im.size, {})


def _wall(at, size):
    return dict(uid="Walls", collider=False, parts=[dict(op="box", at=at, size=size)])


@pytest.mark.parametrize("blocked", ["toon", "genshin"])
def test_shared_opposing_avoids_either_visual_wall(tmp_path, blocked):
    scenes = {s: _compiled_orbit_scene(tmp_path / s) for s in ab.STYLES}
    clear, _ = _orbits(scenes)
    assert clear[0]["eye"][0] > 0 and clear[0]["eye"][2] > 0
    wall = _wall([.35, 1.3, .35], [.12, 2.6, .12])
    scenes[blocked] = _compiled_orbit_scene(tmp_path / "blocked", wall)
    geometry = ab._OrbitGeometry(scenes[blocked])
    assert geometry.rejection(clear[0]["eye"], clear[0]["at"]) == "occluded"
    views, audit = _orbits(scenes)
    assert audit["rejections"][f"{blocked}: occluded"] > 0
    assert views != clear and audit["opposing"] and audit["separation_deg"] == 180
    a, b = [np.subtract(v["eye"][::2], v["at"][::2]) for v in views]
    assert np.dot(a, b) == pytest.approx(-np.linalg.norm(a) * np.linalg.norm(b))


def _orbits(scenes):
    audit = {}
    views = ab._shared_orbits(scenes, {"ceiling_y": 2.6}, audit)
    assert len(views) == 2
    for scene in scenes.values():
        geometry = ab._OrbitGeometry(scene)
        for view in views:
            assert geometry.rejection(view["eye"], view["at"]) is None
    return views, audit


def test_bearing_fallback_and_no_safe_pair(tmp_path):
    # Only the positive quadrant is visible in both rooms.
    scenes = {
        "toon": _compiled_orbit_scene(tmp_path / "a", _wall([-.3, 1.3, 0], [.5, 2.6, 5])),
        "genshin": _compiled_orbit_scene(tmp_path / "b", _wall([0, 1.3, -.3], [5, 2.6, .5])),
    }
    views, audit = _orbits(scenes)
    assert not audit["opposing"] and audit["fallback"]
    angles = [np.degrees(np.arctan2(v["eye"][2], v["eye"][0])) for v in views]
    assert 45 <= abs(angles[0] - angles[1]) <= 90
    scenes["genshin"] = _compiled_orbit_scene(tmp_path / "c", _wall([0, .6, 0], [5, .1, 5]))
    with pytest.raises(ValueError, match="No two shared safe"):
        _orbits(scenes)


def test_eye_floor_and_headroom_are_per_scene(tmp_path):
    scene = _compiled_orbit_scene(tmp_path, _wall([1, 1.75, 1], [1, .05, 1]))
    geometry = ab._OrbitGeometry(scene)
    assert geometry.rejection([3, 1.6, 1], [0, .8, 0]) == "unsupported"
    assert geometry.rejection([1, 1.6, 1], [0, .8, 0]) == "headroom"


@pytest.fixture
def pair(tmp_path):
    room = tmp_path / "dining"
    work = {s: room / f"work_{s}" for s in ab.STYLES}
    cap = _make_synthetic_capture(work["genshin"] / "ingest")
    transforms = read(cap / "transforms.json")
    for i, frame in enumerate(transforms["frames"]):
        frame["timestamp"] = i * .25
    write(cap / "transforms.json", transforms)
    for style, folder in work.items():
        obs = observe_capture(cap, folder)
        binding = dict(style=style, intent=f"Build {style}", style_reason=style,
                       calibration_sha256=obs["calibration_sha256"],
                       objects=[dict(uid="Chair", role="editable", evidence=["f000"]),
                                dict(uid="DiningTable", role="locked"),
                                dict(uid="Floor", role="static")],
                       walk_task=dict(start_xz=[-1, 0], end_xz=[1, 0]), relations=[],
                       exposure_frames=dict(color=[], tracking=[], walk=[]))
        binding["binding_sha256"] = binding_fingerprint(binding, obs)
        write(folder / "stage2_binding.json", binding)
    return work


def test_verified_legacy_upgrade_only(pair):
    folder = pair["toon"]
    path = folder / "stage2_binding.json"
    original = read(path)
    for key in ("binding_sha256", "calibration_sha256"):
        del original[key]
    write(path, original)
    obs = read(folder / "stage1_observation.json")
    meta = folder / "rounds/r0/meta.json"
    meta.parent.mkdir(parents=True)
    write(meta, r0_fingerprint(obs["capture_dir"], original, "toon", obs))
    ab._verify_pair(pair)
    assert read(path) == original
    write(meta, {**read(meta), "binding_sha256": "unverified"})
    with pytest.raises(ValueError, match="Legacy binding"):
        ab._verify_pair(pair)


@pytest.mark.parametrize("change", ["calibration", "canonical", "order", "fingerprint", "role", "extra", "rgb"])
def test_fail_closed_even_for_refingerprinted_binding(pair, change):
    folder = pair["toon"]
    obs = read(folder / "stage1_observation.json")
    path = folder / "stage2_binding.json"
    binding = read(path)
    if change == "calibration":
        obs["calibration_sha256"] = "stale"
    elif change == "canonical":
        obs["t_canon"][0][3] += 1
    elif change == "order":
        obs["key_views"].reverse()
    elif change == "fingerprint":
        binding["binding_sha256"] = "tampered"
    elif change == "rgb":
        capture = Capture(obs["capture_dir"], load_sparse=False)
        capture.raster_path(0, "file_path").write_bytes(capture.raster_path(1, "file_path").read_bytes())
    else:
        if change == "role":
            binding["objects"][0]["role"] = "static"
        else:
            binding["unexpected"] = True
        binding["binding_sha256"] = binding_fingerprint(binding, obs)
    write(path, binding)
    write(folder / "stage1_observation.json", obs)
    with pytest.raises(ValueError):
        ab._verify_pair(pair)


def _sources(pair):
    for style, folder in pair.items():
        obs = read(folder / "stage1_observation.json")
        dest = folder.parent / style.title()
        source = dest / "Source"
        binding = read(folder / "stage2_binding.json")
        plan = None
        if style == "genshin":
            data = ab.assets.procedural_plan(binding).data
            index = ab.assets.BUNDLED / "index.json"
            entry = next(e for e in read(index)["assets"] if e["class"] == "chair")
            raw = (index.parent / entry["file"]).read_bytes()
            data["assets"]["Chair"].update(route="local_library", asset_id=entry["id"],
                                           source_sha256=entry["sha256"],
                                           normalization=fit_asset(raw, entry["span_xyz"], entry=entry))
            data.update(provider_crop_frames=[7], binding_sha256=ab.sha256(ab.assets._canonical(binding)).hexdigest())
            plan = AssetPlan.freeze(data, {"Chair": raw})
            (folder / "asset_plan.json").write_bytes(plan.document)
        groups = [
            dict(uid="DiningTable", parts=[dict(op="box", at=[0, .4, 1.6], size=[1, .8, .5])]),
            dict(uid="Floor", parts=[dict(op="box", at=[0, -.1, 0], size=[5, .2, 5])]),
            dict(uid="Chair", at=[0, 0, -1.5], parts=[dict(op="box", at=[0, .3, 0], size=[.5, .6, .5])]),
        ]
        compile_anime_spec(dict(groups=groups), folder / "creation_build", binding, style, asset_plan=plan)
        views = [{k: v[k] for k in ab.CAMERA} for v in obs["key_views"]]
        config = dict(ambient=.25 if style == "toon" else .4, locked=["Floor", "DiningTable"], editable=["Chair"],
                      relations=[], probe=dict(uid="Chair", shift=[.1, 0, 0]), routes=[], views=views,
                      player=dict(feet=[-1, .035, 0], at=[0, 1.5, 0], height=1.65, radius=.18, walk_m=2))
        dest.mkdir()
        write(folder / "delivery_settings.json", config)
        prepare(folder / "creation_build", source, style, folder / "delivery_settings.json")
        (folder / "rounds/r0").mkdir(parents=True)
        summary = dict(heldout=dict(exposure_complete=True, exclusions={"refinement": [6]}),
                       final_diagnosis=dict(hard_failures=1))
        report = dict(status="ok")
        if style == "genshin":
            write(folder / "rounds/r0/meta.json", r0_fingerprint(obs["capture_dir"], binding, style,
                                                               obs, asset_plan=plan))
            final = ab.refine_gates.diagnose(source, obs, binding, style)
            assert final["passed_hard"]
            summary.update(final_hard_failures=0, final_diagnosis=final)
            report.update(asset_plan_sha256=plan.digest, refinement=summary)
        write(folder / "rounds/refine_summary.json", summary)
        for name in ("Game.zip", "verified.json", "Review.html"):
            (dest / name).write_bytes(b"original")
        write(folder / "create_report.json", report)


def _fake_deliver(source, dest, style, godot, *, settings, render):
    assert render and not dest.exists()
    dest.mkdir()
    _, config, _ = prepare(source, dest / "Source", style, settings)
    assert set(read(settings)) == {"views", "size"}
    assert config["ambient"] == (.25 if style == "toon" else .4)
    with ZipFile(dest / "Game.zip", "w") as archive:
        archive.writestr("Game/world.json", json.dumps(config))
    (dest / "Views").mkdir()
    for i in range(len(config["views"])):
        im = Image.new("RGB", config["size"], (10 * i, 20, 80 if style == "toon" else 180))
        im.putpixel((0, 0), (255, 255, 255))
        im.save(dest / f"Views/{i:02d}.png")
    return dict(godot_version="4.7.test", rendering_device="fixture")


def test_dining_end_to_end_native_capture_depth_and_read_only(pair, monkeypatch):
    _sources(pair)
    room = pair["toon"].parent
    before = {p: digest(p) for p in room.rglob("*") if p.is_file()}
    monkeypatch.setattr(ab.build, "deliver", _fake_deliver)
    argv = ["--root", str(room.parent), "--rooms", "dining", "--godot", sys.executable]
    assert ab.main(argv) == 0
    out = room / "comparison"
    manifest = read(out / "manifest.json")
    assert manifest["status"] == "complete"
    metadata = manifest["reproducibility"]
    assert metadata["hero_index_sha256"] == digest(ab.assets.BUNDLED / "index.json")
    assert metadata["godot_version"] == "4.7.test" and metadata["rendering_device"] == "fixture"
    assert "git_revision" in metadata and "dirty_diff_sha256" in metadata
    settings = read(out / "settings.json")
    assert settings == dict(views=[r["camera"] for r in manifest["views"]], size=[160, 120])
    capture = Capture(manifest["capture_dir"], load_sparse=False)
    assert len(manifest["views"]) == 8
    for i, row in enumerate(manifest["views"]):
        if i < 6:
            f = row["frame"]
            assert row["timestamp"] == f * .25 and row["intrinsics"] == capture.K[f].tolist()
            with Image.open(out / f"original_{i:02d}.png") as im:
                assert np.array_equal(np.asarray(im), capture.image(f))
            assert (out / f"triptych_{i:02d}.png").is_file()
        else:
            assert row["kind"] == "free_orbit" and "frame" not in row
            assert (out / f"orbit_{i:02d}.png").is_file()
    assert len(list(out.rglob("*.png"))) == 30
    assert manifest["heldout"]["scored_ids"] == [11]
    assert all(score["views"] == [11] for score in manifest["heldout"]["scores"].values())
    assert manifest["builds"]["toon"]["residuals"]["hard_failures"] == 1
    candidate = manifest["builds"]["genshin"]
    assert candidate["asset_routes"]["Chair"]["route"] == "local_library"
    assert candidate["route"]["end_displacement_m"] == 0
    assert ab.main(argv) == 1  # A second run cannot replace the evidence.
    assert all(digest(p) == h for p, h in before.items())
    assert manifest["sha256"] == {str(p.relative_to(out)): digest(p) for p in out.rglob("*")
                                  if p.is_file() and p.name != "manifest.json"}


@pytest.mark.parametrize("field", ["size", "views", "ambient", "archive"])
def test_redelivery_drift_fails_closed(pair, monkeypatch, field):
    _sources(pair)

    def drift(source, dest, style, *args, **kwargs):
        _fake_deliver(source, dest, style, *args, **kwargs)
        if style == "genshin" and field == "archive":
            with ZipFile(dest / "Game.zip", "w") as archive:
                archive.writestr("Game/world.json", '{"views": [], "size": [160, 120]}')
        elif style == "genshin":
            path = dest / "Source/delivery.json"
            write(path, {**read(path), field: None})

    monkeypatch.setattr(ab.build, "deliver", drift)
    room = pair["toon"].parent
    with pytest.raises(ValueError, match="(settings|viewport) changed"):
        ab.compare_room(room, room, sys.executable)
    assert read(room / "comparison/manifest.json")["status"] == "failed"


def test_mixed_sizes_preserve_archive_and_global_camera_order(pair, monkeypatch):
    _sources(pair)
    monkeypatch.setattr(ab.build, "deliver", _fake_deliver)
    room = pair["toon"].parent
    out = room / "comparison"
    sources = {s: room / s.title() / "Source" for s in ab.STYLES}
    configs = {s: read(src / "delivery.json") for s, src in sources.items()}
    rows = [dict(camera=v, size=[128, 96] if i in (1, 3) else [160, 120])
            for i, v in enumerate(configs["toon"]["views"])]
    batches = []
    ab._render(out, sources, configs, rows, sys.executable, batches)
    assert [b["indices"] for b in batches] == [[0, 2, 4, 5], [1, 3]]
    for batch in batches:
        folder = out / batch["folder"]
        assert read(folder / "settings.json") == dict(
            views=[rows[i]["camera"] for i in batch["indices"]], size=batch["size"])
        for style in ab.STYLES:
            for local, index in enumerate(batch["indices"]):
                raw = folder / style.title() / f"Views/{local:02d}.png"
                assert raw.read_bytes() == (out / style.title() / f"Views/{index:02d}.png").read_bytes()


def test_strict_route_retries_68cm_doorway(tmp_path):
    walls = [dict(uid=uid, parts=[dict(op="box", at=[x, .5, -1.25], size=[1.66, 1, 1.5])])
             for uid, x in (("Left", -1.17), ("Right", 1.17))]
    scene = _compiled_orbit_scene(tmp_path, *walls, floor_size=4)
    a, b = [0, -1.2], [0, 1.2]
    assert ab.compile.check_walk_corridor(scene, a, b, {}, strict=True)["reachable"]
    boundary = []
    grid = ab.compile._build_walk_grid(scene, {}, strict=True, boundary=boundary)
    with pytest.raises(ValueError):
        ab.compile._walk_waypoints(scene, a, b, {}, strict=True, grid_data=(grid, boundary))
    player, routes = ab.compile._plan_walk_route(scene, a, b, {}, strict=True)
    result = ab._route(scene, {}, dict(start_xz=a, end_xz=b), dict(player=player, routes=routes))
    assert not result["failures"]


def test_route_checks_spawn_distance_last_waypoint_and_unsupported_segment(tmp_path):
    scene = _compiled_orbit_scene(tmp_path / "floor")
    config = dict(player=dict(feet=[-1, .035, 0], at=[3, 1, 0], walk_m=1), routes=[])
    task = dict(start_xz=[-1, 0], end_xz=[.46, 0])
    result = ab._route(scene, {}, task, config)
    assert result["end_displacement_m"] == pytest.approx(.46)
    assert "0.45" in result["failures"][0]
    config["routes"] = [{"from": [0, 0], "to": [.46, 0]}]
    assert not ab._route(scene, {}, task, config)["failures"]
    config["routes"] = [{"from": [0, 0], "to": [4, 0]}, {"from": [4, 0], "to": [.46, 0]}]
    result = ab._route(scene, {}, task, config)
    assert result["end_displacement_m"] == 0
    assert any("Unsupported" in f for f in result["failures"])
    task["start_xz"] = [-4, 0]
    assert any("Unreachable" in f for f in ab._route(scene, {}, task, config)["failures"])


def test_legacy_control_without_geometry_provenance_cannot_supply_heldout_score(pair, monkeypatch):
    _sources(pair)
    path = pair["toon"] / "stage1_observation.json"
    old = read(path)
    del old["geometry_sample_frames"], old["geometry_used_test_fallback"]
    write(path, old)
    monkeypatch.setattr(ab.build, "deliver", _fake_deliver)
    room = pair["toon"].parent
    ab.compare_room(room, room, sys.executable)
    held = read(room / "comparison/manifest.json")["heldout"]
    assert held["reason"] == "Missing exposure provenance" and held["scored_ids"] == []


def test_incomplete_exposures_never_reuse_unpaired_score(pair):
    obs = read(pair["genshin"] / "stage1_observation.json")
    audits = {s: dict(exposures={"evidence": [0]}, exposure_complete=s == "genshin") for s in ab.STYLES}
    held = ab._common_depth(obs, pair, audits)
    assert held["reason"] == "Missing exposure provenance"
    assert held["unverified_candidates"] == [6, 7, 11]
    assert held["count"] == 0 and held["scored_ids"] == []
    assert held["scores"] == {"toon": None, "genshin": None}


@pytest.mark.parametrize("preview", [None, "preview_dir", "delivery_dir", "preview_destination"])
def test_failed_candidate_keeps_diagnostics_and_comparisons(pair, monkeypatch, preview):
    _sources(pair)
    monkeypatch.setattr(ab.build, "deliver", _fake_deliver)
    room = pair["genshin"].parent
    path = pair["genshin"] / "rounds/refine_summary.json"
    summary = read(path)
    summary.pop("heldout")
    summary["final_hard_failures"] = 2
    summary["final_diagnosis"].update(hard_failures=2, passed_hard=False, probe_ok=False, route_reachable=False)
    write(path, summary)
    report = pair["genshin"] / "create_report.json"
    data = dict(read(report), refinement=summary)
    delivery = room / "Genshin"
    if preview:
        draft = pair["genshin"] / "preview-test/draft"
        draft.parent.mkdir()
        delivery = delivery.rename(draft)
        data[preview] = str(delivery)
        data.update(status="preview_failed", engineering_passed=False, acceptance=ab.engineering_acceptance(summary))
    write(report, data)
    config = delivery / "Source/delivery.json"
    data = read(config)
    data["player"]["walk_m"] = 1.5
    write(config, data)
    with pytest.raises(ValueError, match="engineering checks"):
        ab.compare_room(room, room, sys.executable)
    manifest = read(room / "comparison/manifest.json")
    candidate = manifest["builds"]["genshin"]
    assert candidate["source"] == str(delivery / "Source")
    assert manifest["status"] == "failed" and len(manifest["failures"]) == 2
    assert candidate["residuals"]["hard_failures"] == 2
    assert candidate["route"]["end_displacement_m"] == .5
    assert manifest["heldout"]["count"] == 0
    assert "orbit_07.png" in manifest["sha256"]


def test_runbook_invocation_and_single_room_routing(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(ab, "compare_room", lambda *args: calls.append(args))
    monkeypatch.setenv("GODOT", sys.executable)
    root, living = tmp_path / "out", tmp_path / "control"
    args = ["--root", str(root), "--living-reference", str(living)]
    assert ab.main(args) == 0
    assert calls == [(root / "living", living, sys.executable),
                     (root / "dining", root / "dining", sys.executable)]
    calls.clear()
    assert ab.main(args + ["--rooms", "living"]) == 0
    assert calls == [(root / "living", living, sys.executable)]
    with pytest.raises(SystemExit):
        ab.main(args + ["--rooms", "living,living"])


@pytest.mark.parametrize("defect, message", [
    ("geometry", "geometry digest"), ("plan", "plan digest"), ("static", "Floor"),
    ("placement", "local library placement"), ("hard", "hard diagnostics"),
])
def test_genshin_evidence_required(pair, monkeypatch, defect, message):
    _sources(pair)
    folder = pair["genshin"]
    room = folder.parent
    monkeypatch.setattr(ab.build, "deliver", _fake_deliver)
    report = read(folder / "create_report.json")
    summary = report["refinement"]
    if defect == "geometry":
        del summary["final_diagnosis"]["geometry_sha256"]
    elif defect == "plan":
        del report["asset_plan_sha256"]
    elif defect == "hard":
        summary["final_diagnosis"]["collisions"] = [["Chair", "DiningTable"]]
    elif defect == "static":
        path = room / "Genshin/Source/delivery.json"
        config = read(path)
        config["locked"].remove("Floor")
        write(path, config)
    else:
        path = folder / "asset_plan.json"
        data = read(path)
        data["assets"]["Chair"]["route"] = ab.assets.FALLBACK
        write(path, data)
        report["asset_plan_sha256"] = digest(path)
        meta = folder / "rounds/r0/meta.json"
        write(meta, dict(read(meta), asset_plan_sha256=digest(path)))
    write(folder / "rounds/refine_summary.json", summary)
    write(folder / "create_report.json", report)
    with pytest.raises(ValueError, match=message):
        ab.compare_room(room, room, sys.executable)
    assert read(room / "comparison/manifest.json")["status"] == "failed"


def test_wrong_delivered_living_probe_and_dining_contract():
    config = dict(probe=dict(uid="PetBed"), locked=["DiningTable"], editable=["PetBed"])
    with pytest.raises(ValueError, match="SmallChest"):
        ab._interaction_contract("living", {"SmallChest": "editable", "PetBed": "editable"}, config)
    with pytest.raises(ValueError, match="editable chair"):
        ab._interaction_contract("dining", {"DiningTable": "locked", "PetBed": "editable"}, config)
    with pytest.raises(ValueError, match="locked table"):
        ab._interaction_contract("dining", {"DiningTable": "editable"}, config)


def test_frozen_toon_static_omission_keeps_panels_but_fails_contract(pair, monkeypatch):
    _sources(pair)
    work = pair["toon"]
    room = work.parent
    binding = read(work / "stage2_binding.json")
    for key in ("binding_sha256", "calibration_sha256"):
        del binding[key]
    write(work / "stage2_binding.json", binding)
    obs = read(work / "stage1_observation.json")
    write(work / "rounds/r0/meta.json", r0_fingerprint(obs["capture_dir"], binding, "toon", obs))
    config = room / "Toon/Source/delivery.json"
    write(config, dict(read(config), locked=["DiningTable"]))
    monkeypatch.setattr(ab.build, "deliver", _fake_deliver)
    with pytest.raises(ValueError, match="static lock for Floor"):
        ab.compare_room(room, room, sys.executable)
    manifest = read(room / "comparison/manifest.json")
    assert manifest["status"] == "failed" and "orbit_07.png" in manifest["sha256"]


def test_capture_metadata_from_engine_output(tmp_path, monkeypatch):
    output = ("Godot Engine v4.7.2.stable.official - https://godotengine.org\n"
              "Metal - Forward+ - Using Device #0: Example GPU\nCAPTURE PASS proof 2\n")
    result = ab.subprocess.CompletedProcess([], 0, stdout=output)
    monkeypatch.setattr(ab.build.subprocess, "run", lambda *a, **kw: result)
    record = {}
    count = ab.build.launch("fake", tmp_path, "offline", [], "CAPTURE PASS proof ", render=True, metadata=record)
    assert count == "2"
    assert record == dict(godot_version="4.7.2.stable.official",
                          rendering_device="Metal - Forward+ - Using Device #0: Example GPU")


@pytest.mark.parametrize("separate_control, expected", [(True, "frozen living-room"), (False, None)])
def test_living_role_count_distinguishes_frozen_and_matched_controls(tmp_path, monkeypatch, separate_control, expected):
    living = tmp_path / "living"
    living.mkdir()
    control = tmp_path / "frozen_control" if separate_control else living
    obs = dict(capture_dir="synthetic", key_views=[dict(frame=i) for i in [1, 2, 3, 5, 8, 10]])
    objects = [dict(uid="SmallChest", role="editable")] + [dict(uid=f"Decor{i}", role="locked") for i in range(12)]
    monkeypatch.setattr(ab, "_verify_pair", lambda work: (obs, {s: dict(objects=objects) for s in ab.STYLES}))
    capture = Mock(side_effect=RuntimeError("reached capture"))
    monkeypatch.setattr(ab, "Capture", capture)
    if expected:
        with pytest.raises(ValueError, match=expected):
            ab.compare_room(living, control, sys.executable)
        capture.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="reached capture"):
            ab.compare_room(living, control, sys.executable)
        capture.assert_called_once_with(obs["capture_dir"], load_sparse=False)
