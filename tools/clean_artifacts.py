"""Remove selected, reproducible outputs from completed Scenon experiments."""
import argparse
from collections import Counter
from pathlib import Path
import os
import re
import stat
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
# Only these historical studies emitted the trial bundles below.
MOTION = {"formation420", "world421", "boundary422", "repair423", "furniture424"}
GODOT = {"art-pr", "astra-stage", "diorama", "duo", "scenon", "style-review", "world-lab"}
FILMS = {
    "hero": "Walkthrough.mp4", "hero_r1": "ABC.mp4", "hero_r2": "ABC.mp4",
    "hero_r3": "Compare.mp4", "ink51": "Scenon-Ink.mp4",
    "ink52": "Scenon-52.mp4", "ink54": "Scenon-Toon-54.mp4",
}
OLAT = {"ink53": {"confirm", "sealed", "replica"}, "ink54": {"olat", "olat2"}}
STUDIES = MOTION | GODOT | FILMS.keys() | OLAT.keys() | {"furniture425", "intent414"}
PROTECTED = {"raw", "source", "reference", "capture", "private", "downloads",
             "OLAT", "choice", "bridge", "original", "fixtures", "input", "inputs"}


# Render directories relative to outputs, with their completed encodes.
RENDERS = {
    **{f"joint5{i}/Blind/movie": f"Scenon-5{i}.mp4" for i in range(7, 14)},
    "joint512/Loft/movie": "Loft.mp4",
    "joint513/Annex/movie": "Annex.mp4",
    "intent61/Selected/movie": "Scenon-61.mp4",
    "intent62/replica/case/S13/movie": "Scenon-62.mp4",
    "intent63/replica/case/S02/movie": "Scenon-63.mp4",
    "intent64/primary/case/S64/movie": "Scenon-64.mp4",
    "intent65/primary/case/S51/movie": "Scenon-65.mp4",
    "intent66/check-replica/S46/movie": "Scenon-66.mp4",
    "intent66/extra2/case/S01/movie": "Scenon-66-E.mp4",
    "audit70/movie": "Line11.mp4",
    "creation71/final/movie": "final/Saltwind.mp4",
    "critique72/final/movie": "final/Scenon72.mp4",
    "evidence73/final/movie": "final/Scenon73.mp4",
    "ink55/frames": "Scenon-55.mp4",
    **{f"unseen/N{i}/frames": f"N{i}/Walk.mp4" for i in range(1, 4)},
    "designer/frames": "StudioWalkthrough.mp4",
    "designer/local/frames": "local/LocalArt.mp4",
    "designer/replace/frames": "replace/AssetReplacement.mp4",
    "designer/roundtrip/frames": "roundtrip/BlenderRoundTrip.mp4",
}
STUDIES |= {name.split("/")[0] for name in RENDERS} | {"composition413"}


def complete_movie(video, count):
    try:
        import cv2
    except ImportError:
        return False
    reader = cv2.VideoCapture(str(video))
    try:
        return (reader.isOpened() and reader.get(cv2.CAP_PROP_FRAME_COUNT) == count
                and all(reader.grab() for _ in range(count)) and not reader.grab())
    finally:
        reader.release()


def rendered_frames(root, directory, files):
    relative = directory.relative_to(root)
    movie = RENDERS.get(relative.as_posix())
    if not movie:
        return
    study = relative.parts[0]
    ext = "jpg" if study in {"designer", "unseen"} else "png"
    video = root / study / movie
    if video.resolve() != video or not video.is_file():
        return
    frames = sorted(f for f in files if re.fullmatch(r"[0-9]{4}\." + ext, f))
    if not frames or frames != [f"{i:04d}.{ext}" for i in range(len(frames))]:
        return
    paths = [(directory / f, signature(directory / f)) for f in frames]
    encoded_at = video.stat().st_mtime_ns
    if any(not state or state[3] > encoded_at for _, state in paths):
        return
    if complete_movie(video, len(frames)):
        for path, state in paths:
            yield path, "encoded frames", state


def category(rel, films):
    """Match repo-relative output names, never arbitrary paths or entire studies."""
    study, *parts = rel.parts
    if not parts or PROTECTED.intersection(parts):
        return None
    path = "/".join(parts)
    if study in GODOT and re.fullmatch(r".+/\.godot/imported/[^/]+-[0-9a-f]{32}\.(ctex|scn|md5)", path):
        return "Godot imports"
    # These viewers embed direct links to experiment-specific motion GLBs.
    if (study == "boundary422" and parts[0] in {"blind", "spill"} or
            study == "repair423" and path.startswith("stress/previous/")) and "edits" in parts:
        return None
    if study in MOTION and re.fullmatch(
            r".+/(move|undo)/(scene\.glb|models/[A-Za-z0-9_-]+\.npz)", path):
        return "motion trials"
    if study == "furniture425" and re.fullmatch(
            r"pin_(baseline|stress/[^/]+/baseline)/u\d+/trial_[012]/moved\.glb", path):
        return "pin trials"
    # The 4.13 README identifies final/ as the superseded pilot.
    if study == "composition413" and re.fullmatch(
            r"final/(blind|challenge|fresh|new|repeat|replication|unseen)/trial_[01]_[012]/"
            r"(before|deleted|moved|restored|whole)\.glb", path):
        return "pilot meshes"
    if study == "intent414" and re.fullmatch(
            r"(development_v[12]|resample/runs)/[^/]+/op_\d+/trial_\d+/moved\.glb", path):
        return "development trials"
    if study in films:
        if study.startswith("ink") and re.fullmatch(r"frames/\d{4}\.png", path):
            return "encoded frames"
        if study.startswith("hero") and re.fullmatch(r"((A|B|Control|new|S[123])/)?frames/\d{4}\.jpg", path):
            # Preserve original evaluation views for the contribution study.
            if study == "hero_r3" and int(rel.stem) % 200 == 0:
                return None
            return "encoded frames"
    if study in OLAT:
        if len(parts) == 2 and parts[0] in OLAT[study] and parts[1] in {"fit.npz", "hull.npz", "test.npz"}:
            return "derived light arrays"
        if re.fullmatch(r"(regional|predictions|recheck)/[^/]+/\d+/(maps|secondary|prediction)\.npz", path):
            return "derived light arrays"
    return None


def signature(path):
    info = path.lstat()
    if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_blocks


def candidates(root, studies):
    if root.is_symlink() or not root.is_dir() or (root / ".git").exists():
        raise ValueError("Expected a local outputs directory")
    for study in sorted(set(studies) & STUDIES):
        folder = root / study
        if folder.is_symlink() or not folder.is_dir():
            continue
        video = folder / FILMS.get(study, "")
        films = {study} if study in FILMS and video.is_file() and not video.is_symlink() and video.stat().st_size else set()
        for directory, children, files in os.walk(folder):
            if ".git" in children or ".git" in files:
                children.clear()
                continue
            children[:] = [n for n in children if n not in PROTECTED]
            yield from rendered_frames(root, Path(directory), files)
            for filename in files:
                path = Path(directory) / filename
                rel = path.relative_to(root)
                kind = category(rel, films)
                if not kind:
                    continue
                if kind == "derived light arrays" and len(rel.parts) == 3:
                    lights = path.parent / "OLAT"
                    if lights.is_symlink() or not lights.is_dir() or not any(lights.glob("*/Lights/*/raw_undistorted/*.jpg")):
                        continue
                if kind == "pilot meshes":
                    reviewed = folder / "runs" / rel.parts[2]
                    if not all((reviewed / name).is_file() and (reviewed / name).stat().st_size
                               for name in ("scene.glb", "review.json", "assessment.json")):
                        continue
                if kind == "Godot imports" and not (path.parents[2] / "project.godot").is_file():
                    continue
                state = signature(path)
                if state:
                    yield path, kind, state


def remove(path, state, root):
    if not path.is_relative_to(root) or path.resolve() != path or signature(path) != state:
        raise RuntimeError(f"Changed since scan: {path}")
    path.unlink()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--apply", action="store_true", help="Permanently delete the listed intermediates")
    cli.add_argument("--list", action="store_true", help="Print each selected path")
    cli.add_argument("--study", action="append", choices=sorted(STUDIES), help="Restrict to one or more runs")
    args = cli.parse_args()
    git = ["git", "-C", str(ROOT)]
    if subprocess.check_output([*git, "ls-files", "--", "outputs"]):
        cli.error("Refusing to clean a tree containing tracked outputs")
    subprocess.run([*git, "check-ignore", "-q", "outputs/"], check=True)
    plan = list(candidates(OUTPUTS, set(args.study or STUDIES)))
    sizes = Counter()
    for path, kind, state in plan:
        if args.list:
            print(path.relative_to(ROOT))
        sizes[kind] += state[-1] * 512
    for kind, size in sorted(sizes.items()):
        print(f"{kind:24} {size / 1e9:8.3f} GB")
    print(f"{len(plan)} files, {sum(sizes.values()) / 1e9:.3f} GB allocated", flush=True)
    if args.apply:
        for path, _, state in plan:
            remove(path, state, OUTPUTS)
        print("Cleanup complete")
    else:
        print("Dry run. Review --list before using --apply.")


if __name__ == "__main__":
    main()
