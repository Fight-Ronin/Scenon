from pathlib import Path

import pytest

from tools.clean_artifacts import STUDIES, candidates, remove


def put(root, name):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"sample")
    return path


def scan(root):
    return {path: state for path, _, state in candidates(root, STUDIES)}


def test_only_named_trial_intermediates(tmp_path):
    root = tmp_path.resolve()
    for path in ("repair423/fresh/choice/option1/move/scene.glb",
                 "repair423/stress/previous/joint/edits/1/after/a/move/scene.glb",
                 "boundary422/blind/after/edits/1/before/a/move/scene.glb",
                 "furniture424/bridge/desk/undo/scene.glb",
                 "intent414/runs/a/op_0/trial_1/moved.glb",
                 "intent414/development_v2/raw/op_0/trial_1/moved.glb",
                 "repair423/a/model/scene.glb", "repair423/a/undo/manifest.json",
                 "other/edits/1/move/scene.glb", "ink53/sealed/fit.npz",
                 "ink53/sealed/raw/lowres_wide.zip", "ink56/frames/0001.png"):
        put(root, path)
    trial = put(root, "repair423/repeat1/edits/1/after/a/move/scene.glb")
    assert set(scan(root)) == {trial}
    trial.write_bytes(b"replacement")
    state = scan(root)[trial]
    trial.write_bytes(b"changed after preview")
    with pytest.raises(RuntimeError):
        remove(trial, state, root)
    remove(trial, scan(root)[trial], root)
    assert not scan(root)


def test_keep_frames_without_movie_and_preserve_reference_views(tmp_path):
    root = tmp_path.resolve()
    frame = put(root, "hero_r3/S1/frames/0001.jpg")
    put(root, "hero_r3/S1/frames/0200.jpg")
    assert not scan(root)
    put(root, "hero_r3/Compare.mp4")
    assert set(scan(root)) == {frame}


def test_no_symlinks_hardlinks_or_nested_repositories(tmp_path):
    root = tmp_path.resolve()
    src = put(root, "capture/input")
    base = root / "repair423"
    base.mkdir()
    (base / "linked").symlink_to(src.parent)
    put(root, "capture/move/scene.glb")
    put(root, "repair423/subrepo/.git/HEAD")
    put(root, "repair423/subrepo/move/scene.glb")
    for item in ("hard", "sym"):
        path = base / item / "move/scene.glb"
        path.parent.mkdir(parents=True)
        if item == "hard":
            path.hardlink_to(src)
        else:
            path.symlink_to(src)
    assert not scan(root)


def test_pilot_requires_reviewed_case_and_preserves_results(tmp_path):
    root = tmp_path.resolve()
    pilot = put(root, "composition413/final/repeat/trial_0_0/moved.glb")
    put(root, "composition413/final/repeat/scene.glb")
    put(root, "composition413/runs/repeat/trial_0_0/moved.glb")
    put(root, "composition413/final/other/trial_0_0/moved.glb")
    for name in ("scene.glb", "review.json", "assessment.json"):
        assert not scan(root)
        put(root, "composition413/runs/repeat/" + name)
    assert set(scan(root)) == {pilot}


def test_render_must_match_complete_current_movie(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    frame = put(root, "joint512/Blind/movie/0000.png")
    put(root, "joint512/Blind/movie/render.log")
    put(root, "joint512/Loft/movie/0000.png")
    put(root, "joint512/raw/movie/0000.png")
    put(root, "joint512/Scenon-512.mp4")
    assert not scan(root)  # Invalid movie.
    monkeypatch.setattr("tools.clean_artifacts.complete_movie", lambda video, size: size == 1)
    assert set(scan(root)) == {frame}
    put(root, "joint512/Blind/movie/0002.png")
    assert not scan(root)
