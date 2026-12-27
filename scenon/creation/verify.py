"""Compare editable GLBs against fixed, calibrated observations.

Use a new view name whenever its evidence changes. Keep candidate selection
separate from held-out evaluation. Distances and OpenCV camera Z are in metres.
The score measures observed geometry only, never aesthetic quality.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import shutil

import numpy as np

from scenon.core.visibility import depth_buffer
from scenon.core.scene import load_geometry

# Archived 7.3 controls still import this name.
_geometry = load_geometry


@dataclass(frozen=True)
class View:
    name: str
    K: np.ndarray
    cam_to_world: np.ndarray
    depth: np.ndarray
    mask: np.ndarray | None = None


def _validated(view):
    k, pose, depth = (np.asarray(a, float) for a in (view.K, view.cam_to_world, view.depth))
    if (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0
            or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] or k[1, 0]):
        raise ValueError("expected positive focal lengths and zero-skew K")
    if (pose.shape != (4, 4) or not np.isfinite(pose).all()
            or not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0):
        raise ValueError("expected rigid OpenCV cam_to_world")
    valid = np.isfinite(depth) & (depth > 0)
    if view.mask is not None:
        if np.shape(view.mask) != depth.shape:
            raise ValueError("mask must match depth")
        valid &= np.asarray(view.mask, bool)
    if depth.ndim != 2 or not valid.any():
        raise ValueError(f"no usable depth image in {view.name}")
    return View(view.name, k, pose, np.where(valid, depth, 0))


def validated_views(views):
    """Validate once and zero masked or invalid depths before projection."""
    seen = set()
    for view in views:
        if not isinstance(view.name, str) or not view.name.strip() or view.name in seen:
            raise ValueError("expected unique nonempty view names")
        seen.add(view.name)
        yield _validated(view)
    if not seen:
        raise ValueError("expected observations")


def render(view, vertices, faces):
    pose = view.cam_to_world
    return depth_buffer(vertices, faces, pose[:3, :3].T, pose[:3, 3],
                        view.K, view.depth.shape[::-1], .01)


def _cells(shape, y, x, owner, credit, delta, chosen):
    """Summarize the same observed pixels in a 4 × 4 grid, including missed rays."""
    h, w = shape
    cells = {}
    for i in range(4):
        top, bottom = i*h//4, (i+1)*h//4
        band = (top <= y) & (y < bottom)
        for j in range(4):
            left, right = j*w//4, (j+1)*w//4
            keep = band & (left <= x) & (x < right)
            groups = owner[keep]
            if len(groups) < max(8, (bottom-top)*(right-left)*.2):
                continue
            hit = groups >= 0
            main = int(np.bincount(groups+1).argmax())-1
            cells[f"{i},{j}"] = dict(
                score=float(credit[keep].mean()), pixels=len(groups), coverage=float(hit.mean()),
                owner=chosen[main] if main >= 0 else None,
                signed_m=float(np.median(delta[keep][hit])) if hit.any() else None)
    return cells


def _score(view, merged, owners, chosen, tolerance, cells):
    k, pose, depth = view.K, view.cam_to_world, view.depth
    valid = depth > 0
    predicted, face = render(view, merged.vertices, merged.faces)
    y, x = np.nonzero(valid)
    ids = face[valid]
    hit = ids >= 0
    owner = np.where(hit, owners[ids], -1)
    delta = predicted[valid] - depth[valid]
    error = np.abs(delta)
    credit = 1 - np.minimum(error / (3 * tolerance), 1.0)
    evidence = dict(K=k.tolist(), cam_to_world=pose.tolist(), shape=list(depth.shape),
                    pixels=len(ids), centroid=[float(x.mean()), float(y.mean())],
                    mean_depth_m=float(depth[valid].mean()))
    # Grouping by face ownership keeps the cost independent of image area per group.
    order = np.argsort(owner, kind="stable")
    boundaries = np.flatnonzero(np.diff(owner[order])) + 1
    groups = {}
    missing = None
    for idx in np.split(order, boundaries):
        group = owner[idx[0]]
        peak = idx[np.argmax(error[idx])]
        sample = dict(x=int(x[peak]), y=int(y[peak]), observed_m=float(depth[y[peak], x[peak]]))
        if group < 0:
            missing = sample
            continue
        sample["delta_m"] = float(delta[peak])
        groups[chosen[group]] = dict(
            pixels=len(idx), score=float(credit[idx].mean()),
            too_near=int((delta[idx] < -tolerance).sum()),
            too_far=int((delta[idx] > tolerance).sum()),
            median_delta_m=float(np.median(delta[idx])), worst=sample)
    row = dict(evidence=evidence, score=float(credit.mean()), coverage=float(hit.mean()),
               within=float((error <= tolerance).mean()), missing=int((~hit).sum()),
               missing_sample=missing, groups=groups)
    if cells:
        row["cells"] = _cells(depth.shape, y, x, owner, credit, delta, chosen)
        if not row["cells"]:
            raise ValueError(f"insufficient cell support in {view.name}")
    return row


def inspect(path, views, *, groups=None, tolerance=.10, cells=False):
    """Render selected top-level groups. Average views equally, missing pixels earn zero.

    Each observed pixel earns max(0, 1 - abs(predicted_z - observed_z)/(3*tolerance)).
    'within' counts hits within tolerance over *all* valid observations.
    """
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("expected positive tolerance")
    path = Path(path)
    merged, owners, table, chosen = load_geometry(path, groups)
    rows = {v.name: _score(v, merged, owners, chosen, tolerance, cells)
            for v in validated_views(views)}
    metrics = {k: float(np.mean([r[k] for r in rows.values()]))
               for k in ("score", "coverage", "within")}
    return dict(source=str(path.resolve()), tolerance=float(tolerance), groups=table,
                selection=None if groups is None else chosen, views=rows, **metrics)


def decide(before, after, *, protected=(), min_gain=0., max_drop=.02):
    """Gate gains by worst per-view score and coverage loss, including protected IDs."""
    protected = sorted(set(protected))
    if not (0 <= min_gain <= 1 and 0 <= max_drop <= 1):
        raise ValueError("expected fractional thresholds")
    reasons = []
    gain = None
    for name in protected:
        if name not in after["groups"]:
            reasons.append(f"missing protected group {name}")
    if before is not None:
        if (before["tolerance"] != after["tolerance"] or before["selection"] != after["selection"]
                or before["views"].keys() != after["views"].keys()):
            raise ValueError("incomparable evaluation settings")
        gain = after["score"] - before["score"]
        if not gain > min_gain + 1e-12:
            reasons.append("insufficient gain")
        for label, old in before["views"].items():
            new = after["views"][label]
            if old["evidence"] != new["evidence"]:
                raise ValueError(f"changed observation {label}")
            for metric in ("score", "coverage"):
                if old[metric] - new[metric] > max_drop:
                    reasons.append(f"{label} {metric} regressed")
            for name in protected:
                if name in old["groups"]:
                    a, b = old["groups"][name], new["groups"].get(name)
                    if (not b or b["pixels"] < (1-max_drop)*a["pixels"]
                            or a["score"] - b["score"] > max_drop):
                        reasons.append(f"{label} protected {name} regressed")
    return dict(accepted=not reasons, reasons=reasons, gain=gain, protected=protected,
                min_gain=min_gain, max_drop=max_drop)


def _save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def record(folder, path, report, *, protected=(), min_gain=0., max_drop=.02):
    """Single-writer journal. Preserve rejected GLBs and atomically publish accepted ones."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if str(Path(path).resolve()) != report["source"]:
        raise ValueError("candidate path does not match report")
    pointer = folder / "active.json"
    previous = json.loads(pointer.read_text())["active"] if pointer.exists() else None
    before = json.loads((folder / previous / "report.json").read_text()) if previous else None
    result = decide(before, report, protected=protected, min_gain=min_gain, max_drop=max_drop)
    versions = (int(p.name[1:]) for p in folder.glob("v*") if p.name[1:].isdigit())
    candidate = f"v{1 + max(versions, default=0):04d}"
    dest = folder / candidate
    dest.mkdir()
    shutil.copyfile(path, dest / "world.glb")
    result.update(candidate=candidate, previous=previous,
                  active=candidate if result["accepted"] else previous)
    _save(dest / "report.json", report)
    _save(dest / "decision.json", result)
    if result["accepted"]:
        _save(pointer, dict(active=candidate))
    return result


def rollback(folder):
    """Restore the previous accepted revision, skipping rejected experiments."""
    folder = Path(folder)
    pointer = folder / "active.json"
    active = json.loads(pointer.read_text())["active"]
    previous = json.loads((folder / active / "decision.json").read_text())["previous"]
    if previous is None:
        raise ValueError("no prior accepted revision")
    result = dict(active=previous, rolled_back=active)
    _save(pointer, result)
    return result
