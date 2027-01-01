"""Private, bounded checkpoint snapshots and publication for Creation replay."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import stat
from tempfile import NamedTemporaryFile, TemporaryDirectory, mkdtemp
from typing import NamedTuple

from ..core.json_io import parse, read
from ..core.paths import local_file, local_path, rename_new as _rename_new
from ..core.styles import WORLD_STYLE_MAP


def _case_insensitive(root):
    def aliases(path):
        other = path.with_name(path.name.swapcase())
        return other.exists() and not other.is_symlink() and os.path.samefile(path, other)

    for path in (root, *root.parents):
        if path.is_mount():
            # The spelling of the mount point itself is governed by the parent volume.
            return next((aliases(p) for p in path.iterdir()
                         if p.name.swapcase() != p.name and not p.is_symlink()), False)
        if path.name.swapcase() != path.name:
            return aliases(path)
    return False


def _disjoint(a: Path, b: Path) -> bool:
    """Compare existing prefixes by identity and missing components by volume semantics."""
    left, right = (next(p for p in (path, *path.parents) if p.exists()) for path in (a, b))
    if not os.path.samefile(left, right):
        # Distinct existing directories can overlap only through an existing ancestor.
        return not ((a == left and any(os.path.samefile(left, p) for p in right.parents))
                    or (b == right and any(os.path.samefile(right, p) for p in left.parents)))
    x, y = a.relative_to(left).parts, b.relative_to(right).parts
    n = min(len(x), len(y))
    if n and _case_insensitive(left):
        return any(i.casefold() != j.casefold() for i, j in zip(x, y))
    return x[:n] != y[:n]


def _paths(work, dest, out, skip, hero_cache):
    work, dest = local_path(work), local_path(dest)
    if skip and out is None:
        out = dest.with_name(dest.name + "_work")
    out = local_path(out) if out is not None else None
    cache = local_path(hero_cache if hero_cache is not None else work / "hero_cache")
    roots = [work, dest] if out is None else [work, dest, out]
    for i, path in enumerate(roots[1:], 1):
        if any(not _disjoint(path, p) for p in roots[:i]):
            raise ValueError("WORK_DIR, DEST and OUT_WORK must be disjoint")
        if not _disjoint(path, cache):
            raise ValueError("Hero cache must be disjoint from DEST and OUT_WORK")
        if path.exists():
            raise FileExistsError(f"Expected a new output directory: {path}")
    return work, dest, out, cache


def _bytes(source, *, limit=None, expected_sha256=None):
    path = local_file(source.parent, source.name)
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW_ANY", getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected regular file: {path}")
        if limit is not None and info.st_size > limit:
            raise ValueError(f"File exceeds byte budget: {path}")
        data = stream.read(info.st_size + 1)
        if len(data) != info.st_size:
            raise ValueError(f"File changed while reading: {path}")
    if expected_sha256 is not None and sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Staged file integrity mismatch: {path}")
    return data


def _snapshot(source, dest, *, expected_sha256=None, limit=None):
    data = _bytes(source, expected_sha256=expected_sha256, limit=limit)
    with dest.open("xb") as output:
        output.write(data)
    return sha256(data).hexdigest()


def _atomic(path, data):
    path = local_file(path.parent, path.name, writing=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as output:
        tmp = Path(output.name)
        try:
            output.write(data)
            output.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def _write_theme(root, theme, *, expected_sha256=None):
    """Only content-addressed tiles may be written alongside the private theme."""
    from ..core.style_spec import load_style_spec, tile_path

    raw = _bytes(Path(theme.source_path), limit=256 << 10, expected_sha256=expected_sha256)
    doc = parse(raw)
    folder = local_path(root / "theme")
    for (key, slot), data in theme.tile_bytes.items():
        name = tile_path(data)
        doc["materials"][key][slot] = name
        _atomic(local_file(folder, name, writing=True), data)
    if theme.tile_bytes:
        raw = json.dumps(doc, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    path = folder / "style.json"
    _atomic(path, raw)
    if load_style_spec(path, work_dir=root).spec_sha256 != theme.spec_sha256:
        raise ValueError("Style changed while staging")
    return sha256(raw).hexdigest()


def _optional(root, name):
    path = local_file(root, name, writing=True)
    return read(path) if path.exists() else None


def _prior_theme(work, *, manifest=None, report=None, pins=None):
    from ..core.style_spec import list_builtin_themes, load_style_spec, tile_path

    if report is None:
        report = _optional(work, "create_report.json") or {}
    if manifest is None:
        manifest = load_manifest(work, report)
    if pins is None and not manifest:
        pins = _optional(work, "asset_plan.json") or {}
    # An old cloud pin can describe its original generator, not the current theme.
    records = (manifest, report) if manifest else (report, pins, _optional(work, "rounds/r0/meta.json") or {})
    ids = {row[k] for row in records for k in ("style_spec_id", "theme_id") if row.get(k)}
    hashes = {row["style_spec_sha256"] for row in records if row.get("style_spec_sha256")}
    path = local_file(work, "theme/style.json", writing=True)
    if manifest and not ids and not hashes:
        # A resumed, now unthemed run may still have an inactive snapshot on disk.
        return None
    if not manifest and not path.exists():
        path = local_file(work, "style.json", writing=True)
    if path.exists():
        theme = load_style_spec(path, work_dir=work)
        if manifest and any(getattr(theme.materials[key], slot) != tile_path(data)
                            for (key, slot), data in theme.tile_bytes.items()):
            raise ValueError("Noncanonical checkpoint theme tile path")
    elif not manifest and len(ids) == 1 and ids <= set(list_builtin_themes()):
        theme = load_style_spec(next(iter(ids)), work_dir=work)
    elif ids or hashes:
        raise ValueError("Missing checkpoint StyleSpec")
    else:
        return None
    if (ids - {theme.id} or hashes - {theme.spec_sha256, theme.legacy_sha256}
            or manifest and manifest["style_spec_sha256"] != theme.spec_sha256):
        raise ValueError("Checkpoint StyleSpec digest or ID mismatch")
    return theme


def _view_bytes(work, observation, expected=None, *, location=None):
    """Read only declared images, validating the whole batch before any staging."""
    images = {}
    budget = 32 << 20
    for view in observation["key_views"]:
        if "image" not in view:  # Legacy camera-only observations.
            continue
        raw = view["image"]
        name = Path(raw).name if isinstance(raw, str) else ""
        if not name or any(c in name for c in ("..", "\\", "\0", ":")):
            raise ValueError("Unsafe key view image")
        # Stage 1 writes absolute paths. Accept only the exact local spelling.
        if raw not in (name, str((location or work) / "views" / name)) or name in images:
            raise ValueError(f"Unsafe or duplicate key view image: {raw}")
        if Path(name).suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise ValueError(f"Unsupported key view image: {name}")
        data = _bytes(work / "views" / name, limit=min(8 << 20, budget))
        budget -= len(data)
        images[name] = data
    hashes = {name: sha256(data).hexdigest() for name, data in images.items()}
    if expected is not None and hashes != expected:
        raise ValueError("Checkpoint view digest mismatch")
    return images, hashes


def check_staged_views(paths, digests):
    for path in paths:
        _bytes(path, limit=8 << 20, expected_sha256=digests[path.name])


def _stage_inputs(work, scratch, theme, observation=None, manifest=None):
    from ..core.style_spec import load_style_spec

    if observation is None:
        observation = read(local_file(work, "stage1_observation.json"))
    if manifest is None:
        manifest = load_manifest(work)
    images, digests = _view_bytes(work, observation, manifest and manifest["view_digests"])
    views = []
    (scratch / "views").mkdir()
    for name, data in images.items():
        staged = scratch / "views" / name
        with staged.open("xb") as output:
            output.write(data)
        views.append(staged)
    theme_sha = None
    if theme:
        theme_sha = _write_theme(scratch, theme)
        theme = load_style_spec(scratch / "theme", work_dir=scratch)
    return views, theme, digests, theme_sha


def _json_digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def refinement_observation_digest(obs):
    # The format marker is added at sealing, after the draft fingerprint is frozen.
    payload = {k: v for k, v in obs.items() if k != "checkpoint_version"}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def resume_recipe(work, manifest):
    """Parse exactly the round-zero bytes authenticated by the checkpoint."""
    path = work / "rounds/r0/spec.json"
    if not manifest:
        return read(local_file(work, "rounds/r0/spec.json"))
    if manifest.get("r0_spec_sha256") is None:
        return None  # A zero-round run may have left unrelated draft files in place.
    raw = _bytes(path)
    if sha256(raw).hexdigest() != manifest.get("r0_spec_sha256"):
        raise ValueError("Checkpoint r0_spec_sha256 digest mismatch")
    return parse(raw)


def _documents(obs, binding, spec, plan):
    return dict(observation_sha256=_json_digest(obs), binding_sha256=_json_digest(binding),
                spec_sha256=_json_digest(spec), asset_plan_sha256=_json_digest(plan) if plan is not None else None)


def scene_root(work, style):
    if style in WORLD_STYLE_MAP:
        return local_path(work / "world_build" / WORLD_STYLE_MAP[style])
    return local_path(work / "creation_build")


def backup_refinement(root, scratch):
    """Keep the accepted build and its plan-dependent replay records recoverable."""
    # Exposure history records actual frames seen, even on failed attempts.
    restore = ExitStack()
    folder = scratch / "accepted"
    folder.mkdir()
    for name in ("rounds/r0/meta.json", "rounds/r0/spec.json", "rounds/r0/diagnosis.json",
                 "rounds/refine_summary.json", "stage3_spec.json", "delivery_settings.json",
                 "creation_build/world.glb", "creation_build/world.json"):
        path = local_file(root, name, writing=True)
        if path.exists():
            saved = folder / path.name
            shutil.copy2(path, saved)
            restore.callback(saved.replace, path)
        else:
            restore.callback(path.unlink, missing_ok=True)
    return restore


@contextmanager
def checkpoint_update(root, *, pending_plan=None, theme=None):
    """Roll back checkpoint metadata together if sealing or report publication fails."""
    # Sealing also adds the checkpoint version marker to legacy observations.
    names = ["create_report.json", "checkpoint_manifest.json", "stage1_observation.json"]
    if pending_plan is not None:
        names.append("asset_plan.json")
    if theme:
        names.append("theme/style.json")
    prior = {}
    for name in names:
        path = local_file(root, name, writing=True)
        prior[path] = _bytes(path) if path.exists() else None
    try:
        if pending_plan is not None:
            _atomic(root / "asset_plan.json", pending_plan.document)
        if theme:
            _write_theme(root, theme)
        with TemporaryDirectory(dir=root, prefix="report-") as folder:
            staged = Path(folder) / "create_report.json"
            yield staged
            staged.replace(root / staged.name)
    except BaseException:
        for path, data in reversed(prior.items()):
            if data is None:
                path.unlink(missing_ok=True)
            elif not path.exists() or _bytes(path) != data:
                _atomic(path, data)
        raise


def save_manifest(root, obs, binding, spec, theme, alive, report, *, asset_plan_used, accepted_geometry,
                  location=None, view_digests=None, r0_spec_used=False, expected_recipe=None):
    """Seal the accepted on-disk checkpoint. The caller writes the matching report."""
    from ..core.glb import geometry_digest

    plan = read(local_file(root, "asset_plan.json")) if asset_plan_used else None
    fields = _documents(obs, binding, spec, plan)
    for key, filename in (("observation", "stage1_observation"), ("binding", "stage2_binding"), ("spec", "stage3_spec")):
        if _json_digest(read(local_file(root, filename + ".json"))) != fields[key + "_sha256"]:
            raise ValueError(f"Changed checkpoint {filename}")
    if "asset_plan_sha256" in report and fields["asset_plan_sha256"] != report["asset_plan_sha256"]:
        raise ValueError("Changed asset_plan.json")
    # Camera-only legacy observations have no image inventory to authenticate.
    _, views = _view_bytes(root, obs, {} if view_digests is None else view_digests, location=location)
    style = binding["style"]
    actual = geometry_digest(scene_root(root, style), native=style in WORLD_STYLE_MAP)
    if actual != accepted_geometry:
        raise ValueError("Accepted geometry digest changed during checkpoint finalization")
    fields["r0_spec_sha256"] = None
    if r0_spec_used:
        raw = _bytes(root / "rounds/r0/spec.json")
        if expected_recipe is not None and _json_digest(parse(raw)) != _json_digest(expected_recipe):
            raise ValueError("Changed checkpoint rounds/r0/spec.json")
        fields["r0_spec_sha256"] = sha256(raw).hexdigest()
    if type(obs.get("checkpoint_version")) is not int or obs["checkpoint_version"] != 1:
        marked = dict(obs, checkpoint_version=1)
        fields["observation_sha256"] = _json_digest(marked)
        _atomic(root / "stage1_observation.json", json.dumps(marked, indent=2, ensure_ascii=False).encode())
    manifest = dict(version=1, **fields, geometry_sha256=actual,
                    style_spec_sha256=theme.spec_sha256 if theme else None, view_digests=views, alive=bool(alive))
    report.update(manifest_version=1, accepted_geometry_sha256=manifest["geometry_sha256"], alive=bool(alive),
                  style_spec_sha256=manifest["style_spec_sha256"])
    if theme:
        report["style_spec_id"] = theme.id
    _atomic(root / "checkpoint_manifest.json", json.dumps(manifest, indent=2).encode())


def _modern(row):
    return isinstance(row, dict) and any(type(row.get(k)) is int and row[k] == 1
                                         for k in ("checkpoint_version", "manifest_version"))


def load_manifest(work, report=None):
    path = local_file(work, "checkpoint_manifest.json", writing=True)
    if not path.exists():
        if report is None:
            report = _optional(work, "create_report.json") or {}
        if (_modern(report) or local_file(work, "theme/style.json", writing=True).exists()
                or any(_modern(_optional(work, name))
                       for name in ("stage1_observation.json", "stage2_binding.json", "edit_report.json"))):
            raise ValueError("Missing checkpoint manifest")
        return None  # Explicit legacy path. Original binding and refinement checks still apply.
    doc = read(path)
    if (not isinstance(doc, dict) or type(doc.get("version")) is not int or doc["version"] != 1
            or type(doc.get("alive")) is not bool or not isinstance(doc.get("view_digests"), dict)):
        raise ValueError("Invalid checkpoint manifest or unsupported version")
    for key in ("observation", "binding", "spec", "asset_plan", "geometry", "style_spec", "r0_spec"):
        field = key + "_sha256"
        if key == "r0_spec" and field not in doc:
            continue
        if key in ("asset_plan", "style_spec", "r0_spec") and field in doc and doc[field] is None:
            continue
        if not isinstance(doc.get(field), str) or not re.fullmatch("[a-f0-9]{64}", doc[field]):
            raise ValueError(f"Invalid checkpoint {field}")
    for key, field in (("manifest_version", "version"), ("accepted_geometry_sha256", "geometry_sha256"),
                       ("style_spec_sha256", "style_spec_sha256"), ("alive", "alive")):
        if report and key in report and report[key] != doc[field]:
            raise ValueError(f"Conflicting checkpoint {key}")
    return doc


def verify_manifest(work, manifest, obs, binding, spec, plan, report, *, allow_rebuild=False):
    from ..core.glb import geometry_digest

    for field, value in _documents(obs, binding, spec, plan).items():
        if value != manifest[field]:
            if field == "binding_sha256":
                raise ValueError("Checkpoint binding_sha256 digest mismatch (binding metadata or anchors changed)")
            raise ValueError(f"Checkpoint {field} digest mismatch")
    style = binding["style"]
    root = scene_root(work, style)
    native = style in WORLD_STYLE_MAP
    # Only Creation replay can reconstruct a missing build. _reference must
    # verify the rebuilt pair before any agent, provider or delivery runs.
    if native or not allow_rebuild or local_file(root, "world.glb", writing=True).exists():
        if geometry_digest(root, native=native) != manifest["geometry_sha256"]:
            raise ValueError("Checkpoint geometry digest mismatch")
    _view_bytes(work, obs, manifest["view_digests"])
    return _prior_theme(work, manifest=manifest, report=report, pins=plan)


class CheckpointInputs(NamedTuple):
    observation: dict
    binding: dict
    spec: dict
    plan: dict | None
    report: dict
    manifest: dict | None
    prior: object | None


def checkpoint_inputs(work, *, resume=False) -> CheckpointInputs | None:
    """Read and verify sealed inputs before reuse. Legacy resume may be incomplete."""
    report = _optional(work, "create_report.json") or {}
    manifest = load_manifest(work, report)
    if resume and not manifest:
        return None
    obs, binding, spec = (read(local_file(work, name + ".json"))
                          for name in ("stage1_observation", "stage2_binding", "stage3_spec"))
    plan = _optional(work, "asset_plan.json") if not manifest or manifest["asset_plan_sha256"] else None
    prior = None
    if manifest:
        prior = verify_manifest(work, manifest, obs, binding, spec, plan, report, allow_rebuild=not resume)
    return CheckpointInputs(obs, binding, spec, plan, report, manifest, prior)


def _rollback(dest, published):
    """Quarantine first. Automatic cleanup must never own a competing directory."""
    neutral = Path(mkdtemp(dir=dest.parent, prefix="scenon-rollback-"))
    moved = neutral / "published"
    try:
        try:
            _rename_new(dest, moved)
        except FileNotFoundError:
            return
        if os.path.samestat(moved.lstat(), published):
            shutil.rmtree(moved)
        else:
            _rename_new(moved, dest)
    finally:
        # If restoration failed, leave the displaced directory intact for recovery.
        if not os.path.lexists(moved):
            neutral.rmdir()


@contextmanager
def publication(dest, out=None):
    """Build privately on each target volume, then publish delivery and checkpoint."""
    with ExitStack() as stack:
        def sibling(target):
            target.parent.mkdir(parents=True, exist_ok=True)
            return Path(stack.enter_context(TemporaryDirectory(dir=target.parent, prefix="scenon-edit-")))

        scratch = sibling(out or dest)
        stage = scratch / "checkpoint"
        stage.mkdir()
        delivery = None
        if dest:
            folder = scratch if not out or dest.parent == out.parent else sibling(dest)
            delivery = folder / "delivery"
        yield scratch, stage, delivery
        if dest and out:
            # Hold the inode until rollback is no longer possible, even if unlinked.
            if os.name == "posix":
                fd = os.open(delivery, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
                stack.callback(os.close, fd)
                owned = os.fstat(fd)
            else:
                owned = delivery.lstat()
        if dest:
            _rename_new(delivery, dest)
        try:
            if out:
                _rename_new(stage, out)
        except BaseException:
            if dest:
                _rollback(dest, owned)
            raise
