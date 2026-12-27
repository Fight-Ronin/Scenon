"""Offline camera, chart and clean-project checks for opt-in source projection."""
from io import BytesIO
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

from scenon.core.glb import array, digest, embedded_image, load_glb
from scenon.core.json_io import read, write
from scenon.core.scene import Scene
from scenon.create import projection as project
from scenon.create.bind import binding_fingerprint
from scenon.create.frame import _camera_view_dict, calibration_sha256, evaluation_partition
from scenon.create.restyle import restyle_world
from scenon.creation.construct import World
from scenon.creation.observe import Capture, _Y_UP
from scenon.creation.projection import UNIT, rectify, texture
from scenon.creation.restyle import assert_geometry_preserved
from scenon.delivery.build import deliver
from scenon.delivery.textures import texture_manifest
from scenon.tests.test_genshin_delivery import forward_plus, forward_plus_device, godot, settings
from scenon.tests.test_restyle import (DINING, LIVING, _archive_available, _fixture as checkpoint,
                                      _tree, _verified, offline)


def _pattern():
    y, x = np.indices((240, 320))
    value = np.where(((x-88)//24 + (y-72)//24) % 2, 245, 20)
    return np.stack([value, np.where(x < 160, 50, 200), np.where(y < 120, 230, 30)], -1).astype("uint8")


def _fixture(tmp, *, rug=False, count=1, focal=240, offset=0, angle=0, blocker=False,
             depth=None, style="genshin", thickness=.02, relief=False, rail=None, rail_gap=None):
    root = tmp/"scene"
    uid = "WovenField" if rug else "Print"
    label = "Area rug" if rug else "Poster"
    center = [0, .01, 0] if rug else [0, 1.5, 0]
    eye = [0, 2.02, 0] if rug else [offset, 1.5, 2.01]
    world = World(style)
    with world.group(uid, at=center, yaw=0 if rug else np.pi, collider=False):
        world.box([0, 0, 0], [1.2, thickness, .8] if rug else [1.2, .8, thickness],
                  "dacda5", "fabric" if rug else "matte")
        if blocker == "same":
            # Outside the field in local XY, but across the oblique sightline.
            world.box([-.65, 0, -.93], [.08, .5, .02], "dacda5")
        if rail:
            world.box([0, .36, -.013], [1., .016, .012], "594233", rail)
        if rail_gap is not None:
            label = "Framed poster"
            world.box([0, .41 + rail_gap, -.013], [1.2, .02, .012], "594233", "wood")
        if relief:
            if rug:
                world.box([0, .013, 0], [.4, .01, .3], "203040", "fabric")
            else:
                world.ball([0, 0, -.012], [.2, .15, .01], "203040")
    if blocker == "separate":
        with world.group("Veil", collider=False):
            world.box([.65, 1.5, .93], [.08, .5, .02], "dacda5")
    elif blocker is True:
        with world.group("Veil", collider=False):
            world.box([0, 1.5, 1], [.15, .15, .02], "ffaaaa")
    with world.group("Floor"):
        world.box([0, -.1, 0], [6, .2, 6], "faeeee", "wood")
    for x, key in [(-2, "Seat"), (2, "Twin")]:
        with world.group(key):
            world.box([x, .25, 0], [.5]*3, "aaaaaa", "wood")
    view = dict(eye=eye, at=center, fov=53.13, up=[0, 0, -1] if rug else [0, 1, 0])
    world.save(root, **dict(settings(), views=[view], size=[320, 240]))
    cap_dir = tmp/"capture"
    cap_dir.mkdir()
    canon = np.eye(4)
    canon[:3, 3] = [4., -.5, 3.]
    camera = np.eye(4)
    camera[:3, 3] = eye
    camera[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]] if rug else np.diag([1, -1, -1])
    if angle:
        c, s = np.cos(angle), np.sin(angle)
        camera[:3, :3] = [[c, 0, -s], [0, -1, 0], [-s, 0, -c]]
        camera[:3, 3] = np.array(center) - 2 * camera[:3, 2]
    frames = []
    for i in range(count):
        rgb, z = f"sample_{55+i}.png", f"depth_{91+i}.png"
        Image.fromarray(_pattern()).save(cap_dir/rgb)
        Image.fromarray(np.full((240, 320), 2000, "uint16") if depth is None else depth).save(cap_dir/z)
        frames.append(dict(file_path=rgb, depth_file_path=z, w=320, h=240, cx=160., cy=120.,
                           fl_x=focal, fl_y=focal, transform_matrix=np.linalg.solve(canon @ _Y_UP, camera).tolist()))
    write(cap_dir/"transforms.json", dict(coordinate_convention="opencv", depth_scale=.001, frames=frames))
    capture = Capture(cap_dir, load_sparse=False)
    split = evaluation_partition(capture.poses)
    obs = dict(capture_dir=str(cap_dir), t_canon=canon.tolist(), frame_count=count, partition=split,
               camera_floor_path=(canon @ capture.poses)[:, (0, 2), 3].tolist(),
               key_views=[_camera_view_dict(capture, i, canon) for i in range(count)],
               calibration_sha256=calibration_sha256(capture))
    obj = dict(uid=uid, label=label, origin="observed", evidence=[f"f{split['fit'][0]:03d}"],
               lifted_anchors=[dict(frame=split["fit"][0], pixel=[160, 120], part="center")])
    binding = dict(objects=[obj], calibration_sha256=obs["calibration_sha256"],
                   mood=dict(palette_hex=["#ae9450", "#393321"]))
    binding["binding_sha256"] = binding_fingerprint(binding, obs)
    spec = dict(groups=[dict(uid=uid, yaw=0 if rug else 180)])
    return root, obs, binding, spec


def _project(args, style="genshin"):
    return project.project_observed_surfaces(*args, style=style)


def test_homography_checkerboard():
    board = _pattern()[72:168, 88:232]
    quad = np.float32([[21, 40], [282, 10], [249, 225], [48, 192]])
    H = cv2.getPerspectiveTransform(UNIT * np.float32([143, 95]), quad)
    image = cv2.warpPerspective(board, H, (320, 240))
    restored = rectify(image, quad, (144, 96))
    assert np.abs(restored.astype(float)-board).mean() < 3
    assert np.array_equal(restored[12::24, 12::24], board[12::24, 12::24])


@pytest.mark.parametrize("rug", [False, True])
def test_capture_transform_uv_orientation_and_relief(tmp_path, rug):
    args = _fixture(tmp_path, rug=rug, relief=True)
    root = args[0]
    before = Scene.load(root)
    row, = _project(args)["applied"]
    assert row["frame"] == 0 and row["resolution"] == [144, 96]
    assert np.allclose(row["quad"], [[88, 72], [232, 72], [232, 168], [88, 168]])
    assert row["sample_count"] == 289 and row["blocked_samples"] == 0
    assert_geometry_preserved(before, Scene.load(root))
    meta = read(root/"world.json")
    reference = texture_manifest(root/"world.glb", meta)
    doc, binary = load_glb(root/"world.glb")
    names = [k for k, p in meta["parts"].items() if p["projection"] == "source_planar"]
    assert len(names) == 2
    for name in names:
        assert reference[name]["maps"]["albedo"]["srgb"]
        assert reference[name]["maps"]["albedo"]["uv"] == 1
        assert meta["parts"][name]["family"] == ("fabric" if rug else "unlit")
        mesh = next(m for m in doc["meshes"] if m["name"] == name)
        attrs = mesh["primitives"][0]["attributes"]
        uv = array(doc, binary, attrs["TEXCOORD_1"])
        xyz = array(doc, binary, attrs["POSITION"]) + before.instances[row["uid"]].mesh_transform[:3, 3]
        v = xyz[:, 2] if rug else 1.5-xyz[:, 1]
        expected = np.stack([xyz[:, 0]/1.2, v/.8], axis=1) + .5
        assert np.allclose(uv, (4.5 + expected * [143, 95]) / [152, 104])
    with Image.open(BytesIO(embedded_image(doc, binary, len(doc["images"])-1))) as image:
        pixels = np.asarray(image)
        assert image.size == (152, 104)
        assert np.all(pixels[:4] == pixels[4])
        assert pixels[15, 15, 2] > pixels[-15, 15, 2] and pixels[15, -15, 1] > pixels[15, 15, 1]


def test_heldout_frames_never_decoded(tmp_path, monkeypatch):
    args = _fixture(tmp_path, count=11)
    split = args[1]["partition"]
    seen = set()
    original = Capture._read

    def guarded(self, i, key, flags):
        assert i not in split["test"]
        seen.add(i)
        assert self.frames[i]["file_path"] == f"sample_{55+i}.png"
        return original(self, i, key, flags)

    monkeypatch.setattr(Capture, "_read", guarded)
    assert _project(args)["applied"][0]["frame"] == split["fit"][0]
    assert seen == set(split["fit"] + split["guard"])


@pytest.mark.parametrize("opts, reason", [
    (dict(blocker=True), "mesh_occlusion"), (dict(angle=1.), "oblique"),
    (dict(focal=65), "too_small"), (dict(offset=.75), "out_of_bounds"),
    (dict(thickness=.06), "no_planar_field"), (dict(rug=True, thickness=.06), "rug_height"),
    (dict(depth=np.zeros((240, 320), "uint16")), "depth_coverage"),
    (dict(depth=np.full((240, 320), 2500, "uint16")), "depth_disagreement"),
])
def test_projection_visibility_fallback(tmp_path, opts, reason):
    args = _fixture(tmp_path, **opts)
    before = _tree(args[0])
    row, = _project(args)["skipped"]
    assert row["reason"] == reason and before == _tree(args[0])
    if opts.get("blocker"):
        assert row["blockers"] == ["Veil"] and row["blocked_samples"] > 0


def test_oblique_occlusion_within_artwork_batch(tmp_path):
    for owner, uid in [("separate", "Veil"), ("same", "Print")]:
        args = _fixture(tmp_path/owner, angle=.38, blocker=owner)
        before = _tree(args[0])
        row, = _project(args)["skipped"]
        assert row["reason"] == "mesh_occlusion" and row["blockers"] == [uid]
        assert (row["blocked_samples"], row["sample_count"]) == (34, 289)
        assert _tree(args[0]) == before


@pytest.mark.parametrize("gap", [0., .05])
def test_detached_rail_occludes_registered_panel(tmp_path, monkeypatch, gap):
    args = _fixture(tmp_path, rail_gap=gap)
    # Shift up 10 pixels. Only a flush rail should follow the registered field.
    monkeypatch.setattr(project, "_register", lambda rgb, quad, anchors, inset: quad - [0, 10])
    audit = _project(args)
    if gap == 0:
        row, = audit["applied"]
        assert row["blocked_samples"] == 0
        return
    row, = audit["skipped"]
    assert row["reason"] == "mesh_occlusion" and row["blockers"] == ["Print"]
    assert row["predicted"]["blocked_samples"] == 0
    assert (row["blocked_samples"], row["sample_count"]) == (17, 289)


@pytest.mark.parametrize("family", ["wood", "metal"])
def test_inset_frame_rail_keeps_material(tmp_path, family):
    args = _fixture(tmp_path, rail=family)
    root = args[0]
    before = read(root/"world.json")["parts"]
    name, = [key for key, part in before.items() if key.startswith("Print_") and part["family"] == family]
    assert _project(args)["applied"]
    after = read(root/"world.json")["parts"]
    assert after[name] == before[name] and name + "_projected" not in after
    assert sum(p["projection"] == "source_planar" for p in after.values()) == 1


def test_coherent_depth_foreground(tmp_path):
    depth = np.full((240, 320), 2000, "uint16")
    depth[113:128, 150:171] = 1200
    row, = _project(_fixture(tmp_path, depth=depth))["skipped"]
    assert row["reason"] == "depth_foreground" and row["p95_relative_error"] < .15


@pytest.mark.parametrize("change", ["missing", "tamper", "partition", "heldout", "binding", "raster"])
def test_fail_closed_calibration(tmp_path, change):
    args = _fixture(tmp_path, count=11)
    root, obs, binding, _ = args
    before = _tree(root)
    if change == "missing":
        del obs["capture_dir"]
    elif change == "tamper":
        path = Path(obs["capture_dir"])/"transforms.json"
        data = read(path)
        data["frames"][1]["fl_y"] += 1
        write(path, data)
    elif change == "raster":
        (Path(obs["capture_dir"])/"sample_55.png").unlink()
    elif change == "partition":
        obs["partition"]["fit"].extend(obs["partition"]["test"])
        binding["binding_sha256"] = binding_fingerprint(binding, obs)
    elif change == "heldout":
        obs["key_views"] = [obs["key_views"][i] for i in obs["partition"]["test"]]
        binding["binding_sha256"] = binding_fingerprint(binding, obs)
    else:
        binding["objects"][0]["label"] = "Portrait"
    row, = _project(args)["skipped"]
    assert row["reason"] == {"missing": "missing_calibration", "raster": "invalid_calibration_or_raster",
                              "heldout": "no_permitted_frames"}.get(change, "calibration_integrity")
    assert before == _tree(root)


@pytest.mark.parametrize("style", ["toon", "ink"])
def test_nontextured_routes(tmp_path, style):
    args = _fixture(tmp_path, style=style)
    before = _tree(args[0])
    assert _project(args, style)["skipped"][0]["reason"] == "unsupported_style"
    assert before == _tree(args[0])


def test_exclusions():
    for excluded in ("window", "mirror", "screen", "television", "glass", "floor", "fitted carpet",
                     "wall shell", "curtain"):
        assert project._category(dict(origin="observed", uid="Artwork", label=excluded)) is None
    assert project._category(dict(origin="inferred", uid="Painting")) is None
    assert project._category(dict(origin="observed", uid="FramedPicture")) == "artwork"


def test_frame_registration_ambiguity():
    rgb = np.full((240, 320, 3), 245, "uint8")
    quad = np.float32([[100, 60], [220, 60], [220, 180], [100, 180]])
    for size in (55, 80):
        cv2.rectangle(rgb, (160-size, 120-size), (160+size, 120+size), (12, 12, 12), 5)
    with pytest.raises(ValueError, match="uncertain_registration"):
        project._register(rgb, quad, [np.array([160., 120.])], .1)


def test_stylization_deterministic():
    rgb = _pattern()
    def bake(style):
        return texture(rgb, UNIT * [319, 239], np.array([4., 3.]), style, ["#ffeebb"])[0]
    assert bake("endfield") == bake("endfield") != bake("genshin") == bake("genshin")


@pytest.mark.parametrize("gate", ["texture_manifest", "assert_geometry_preserved"])
def test_invalid_rewrite_discarded(tmp_path, monkeypatch, gate):
    args = _fixture(tmp_path)
    before = _tree(args[0])
    def reject(*args):
        raise ValueError("broken candidate")
    monkeypatch.setattr(project, gate, reject)
    assert _project(args)["skipped"][0]["reason"] == "invalid_rewrite"
    assert _tree(args[0]) == before


def test_projection_help_and_no_rtree(tmp_path, monkeypatch):
    help_text = subprocess.check_output([sys.executable, "-E", "-B", "-S", "-m", "scenon", "restyle", "--help"])
    assert b"--project-artwork" in help_text
    monkeypatch.setitem(sys.modules, "rtree", None)
    assert _project(_fixture(tmp_path))["applied"]


def test_projection_disabled_identity(tmp_path, godot, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Projection ran without opt-in")
    monkeypatch.setattr(project, "project_observed_surfaces", forbidden)
    work = checkpoint(tmp_path/"input", "genshin")
    out = tmp_path/"public"
    result = restyle_world(work, out, godot=godot, style="genshin")
    assert result["projection"] == dict(applied=[], skipped=[])
    for name in ("world.glb", "world.json"):
        assert digest(work/"creation_build"/name) == digest(out/"Source"/name)


@pytest.mark.parametrize("work", [DINING, LIVING], ids=["dining", "living"])
def test_projection_v4(tmp_path, work):
    _archive_available(work)
    before = _tree(work)
    obs, binding, spec = (read(work/(k+".json")) for k in ("stage1_observation", "stage2_binding", "stage3_spec"))
    if not Path(obs["capture_dir"]).exists():
        pytest.skip("Original calibrated capture unavailable")
    root = shutil.copytree(work/"creation_build", tmp_path/"private")
    original = _tree(root)
    audit = _project((root, obs, binding, spec))
    assert before == _tree(work)
    if work == DINING:
        assert not audit["skipped"]
        bird, horse = audit["applied"]
        assert [(r["uid"], r["frame"], r["resolution"]) for r in (bird, horse)] == [
            ("BirdArtwork", 0, [64, 75]), ("HorseArtwork", 8, [80, 113])]
        assert bird["quad"][0] == pytest.approx([255, 225], abs=3)
        assert horse["quad"][2] == pytest.approx([644, 496], abs=3)
        assert all(r["blocked_samples"] == r["predicted"]["blocked_samples"] == 0 for r in (bird, horse))
        parts = read(root/"world.json")["parts"]
        assert all(p["projection"] == "source_planar" for name, p in parts.items()
                   if name.startswith(("HorseArtwork_leather", "BirdArtwork_unlit")))
        assert all(p["projection"] != "source_planar" for name, p in parts.items()
                   if name.startswith(("HorseArtwork_wood", "BirdArtwork_metal")))
        assert_geometry_preserved(Scene.load(work/"creation_build"), Scene.load(root))
    else:
        assert not audit["applied"] and _tree(root) == original
        row, = audit["skipped"]
        assert (row["uid"], row["frame"], row["reason"]) == ("PatternedRug", 1, "mesh_occlusion")
        assert row["blockers"] == ["ForegroundSofa"] and row["blocked_samples"] == 32 and row["sample_count"] == 289


def test_restyle_projection_headless(godot, tmp_path):
    _archive_available(DINING)
    if not Path(read(DINING/"stage1_observation.json")["capture_dir"]).exists():
        pytest.skip("Original calibrated capture unavailable")
    out = tmp_path/"public"
    result = restyle_world(DINING, out, godot=godot, style="endfield", project_artwork=True)
    assert result["usage"] == [] and len(result["projection"]["applied"]) == 2
    _verified(result["delivery"])
    metadata = read(out/"Source/world.json")
    rows = texture_manifest(out/"Source/world.glb", metadata)
    for name, part in metadata["parts"].items():
        if part.get("projection") == "source_planar":
            assert rows[name]["maps"]["albedo"]["srgb"]
            assert result["delivery"]["reopen"]["textures"][name]["charts"] == rows[name]["charts"]


@pytest.mark.parametrize("rug", [False, True])
def test_synthetic_headless_srgb(godot, tmp_path, rug):
    args = _fixture(tmp_path, rug=rug, relief=True)
    assert _project(args)["applied"]
    report = deliver(args[0], tmp_path/"delivery", "genshin", godot)
    _verified(report)
    assert any(r["maps"]["albedo"]["uv"] == 1 and r["maps"]["albedo"]["srgb"]
               for r in report["reopen"]["textures"].values() if "albedo" in r["maps"])


@forward_plus
@pytest.mark.parametrize("style", ["genshin", "endfield"])
@pytest.mark.parametrize("rug", [False, True])
def test_forward_plus_projection_contrast(tmp_path, godot, style, rug):
    args = _fixture(tmp_path, style=style, rug=rug, relief=True)
    assert _project(args, style)["applied"]
    out = tmp_path/"render"
    report = deliver(args[0], out, style, godot, render=True)
    _verified(report)
    assert "Using Device #" in report["rendering_device"]
    with Image.open(out/report["frames"][0]) as image:
        pixels = np.asarray(image.convert("RGB"), float)
    samples = pixels[84:168:24, 100:232:24, 0]
    white = (np.indices(samples.shape).sum(0) % 2).astype(bool)
    assert samples[white].mean() > samples[~white].mean() + 35
