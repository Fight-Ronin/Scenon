"""Build one Godot project for both LowPoly and Voxel from world/templates/.

The two rooms share an editable item list, lighting rig and camera route.
Verify edits, collisions and the route in each scene before optional filming.
"""
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.interpolate import CubicSpline

from scenon.core.json_io import read
from .world import STYLES


_TEMPLATES = Path(__file__).parent / "templates"


def _cameras(source: Path) -> dict:
    keys = np.asarray(read(source), dtype=float)
    if (keys.ndim != 2 or keys.shape[1] != 8 or len(keys) < 2
            or keys[0, 0] != 0 or keys[-1, 0] != 20
            or not np.allclose(keys[0, 1:], keys[-1, 1:])):
        raise ValueError("guide.json must describe a closed 20-second route with eight values per key")
    spline = CubicSpline(keys[:, 0], keys[:, 1:], bc_type="clamped")
    route = spline(np.arange(600) / 30).round(7)
    if (not np.isfinite(route).all() or np.any(np.linalg.norm(route[:, :3] - route[:, 3:6], axis=1) <= .1)
            or np.any(np.linalg.norm(route[:, [0, 2]] - route[:, [3, 5]], axis=1) < 1e-4)
            or np.any((route[:, 6] < 1) | (route[:, 6] > 179))):
        raise ValueError("Invalid camera target or field of view in guide.json")
    return {"route": route.tolist(), "check": {}}


def _run(engine, project, name, args, marker, timeout=180):
    log = project.parent / f"{name}.log"
    with log.open("x") as out:
        job = subprocess.run([engine, "--path", project, "--log-file", project / f"{name}.godot.log", *args],
                             stdout=out, stderr=subprocess.STDOUT, timeout=timeout)
    text = log.read_text(errors="replace")
    if job.returncode or marker not in text or "SCRIPT ERROR" in text or "Parse Error" in text:
        raise RuntimeError(f"Godot {name} failed. See {log}\n{text[-1200:]}")


def _encode(frames: Path, root: Path) -> str:
    import cv2

    movie = frames / "Walk.mp4"
    size = (1440, 900)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(movie), cv2.VideoWriter_fourcc(*codec), 30, size)
        if writer.isOpened():
            break
        writer.release()
    else:
        raise RuntimeError("OpenCV could not open an MP4 encoder")
    shots = []
    try:
        for i in range(1200):
            path = frames / f"{i:04d}.jpg"
            image = cv2.imread(str(path))
            if image is None or image.shape != (900, 1440, 3):
                raise RuntimeError(f"Missing or invalid frame {path.name}")
            writer.write(image)
            if i % 200 == 0:
                shots.append(cv2.resize(image, (720, 450), interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
    check = cv2.VideoCapture(str(movie))
    try:
        if check.get(cv2.CAP_PROP_FRAME_COUNT) != 1200 or not check.read()[0]:
            raise RuntimeError("Incomplete or unreadable Walk.mp4")
    finally:
        check.release()
    preview = np.hstack((np.vstack(shots[:3]), np.vstack(shots[3:])))
    if not cv2.imwrite(str(root / "Preview.jpg"), preview):
        raise RuntimeError("Could not write Preview.jpg")
    movie.replace(root / movie.name)
    return codec


def _patterns(rig, project):
    from .direction import textures

    # Share one texture pair among all instances with the same stroke mask.
    # Filenames come only from numeric indices, never from user-supplied IDs.
    suffixes = {}
    local = {}
    for uid, art in rig.get("local_ornaments", {}).items():
        if art is None:
            continue
        key = (tuple(map(tuple, art["tile"])), art["strength"])
        if key not in suffixes:
            suffix = f"_{len(suffixes)}"
            textures(art, project, suffix=suffix)
            suffixes[key] = suffix
        local[uid] = suffixes[key]
    if "local_ornaments" in rig:
        (project / "local_masks.json").write_text(json.dumps(local))
    if "ornament" in rig:
        textures(rig["ornament"], project)


def build_engine(root: Path, engine: Path, *, render: bool = False) -> dict:
    """Build in a fresh output directory. Never load a pre-existing Godot project."""
    root = root.resolve()
    source = root / "effective"
    cameras = _cameras(source / "guide.json")
    ids = read(source / "items.json")
    if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError("items.json requires unique editable IDs")
    expected = []
    for style in STYLES:
        manifest = read(root / style / "manifest.json")
        if not set(ids).issubset(manifest):
            raise ValueError(f"Unknown editable ID in {style}")
        attached = sum(bool(manifest[i].get("collision", True)) for i in ids)
        expected.append(dict(style=style, nodes=len(manifest), edits=len(ids), attached=attached,
                             samples=600, obstructions=[], eye=[], missing=[]))

    project = root / "Godot"
    project.mkdir()
    for name in ("project.godot", "Walk.tscn", "walk.gd", "bake.gd", "verify.gd"):
        shutil.copyfile(_TEMPLATES / name, project / name)
    for name in ("items.json", "rig.json"):
        shutil.copyfile(source / name, project / name)
    rig = read(project / "rig.json")
    _patterns(rig, project)
    (project / "cameras.json").write_text(json.dumps(cameras))
    _run(engine, project, "bake", ["--headless", "--quit-after", "180", "-s", "bake.gd", "--", root],
         "Baked Voxel")
    for style in STYLES:
        if not (project / f"{style}.scn").stat().st_size:
            raise RuntimeError(f"Empty {style} scene")
    report = root / "verified.json"
    report.touch(exist_ok=False)
    _run(engine, project, "verify", ["--headless", "--quit-after", "300", "-s", "verify.gd", "--", report],
         "Verification complete, errors 0")
    rows = read(report)
    if rows != expected:
        raise RuntimeError(f"Unexpected scene, edit, collision or path results in {report}")
    summary = {"project": "Godot", "verified": rows, "rendered": render}
    if render:
        with TemporaryDirectory(prefix="frames-", dir=root) as tmp:
            _run(engine, project, "record", ["--audio-driver", "Dummy", "--disable-vsync", "--", tmp, "film"],
                 "Recorded 1100", timeout=1800)
            summary.update(codec=_encode(Path(tmp), root), video="Walk.mp4", preview="Preview.jpg")
    return summary
