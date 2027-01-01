"""Private textured asset selection. Only the resolver can call a provider or read a library."""
from collections.abc import Collection, Mapping
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Protocol

import cv2
import numpy as np
from PIL import Image

from ..adapters import hero_providers
from ..core.glb import bounded_bytes
from ..core.json_io import parse, read
from ..core.paths import local_file, local_path
from ..core.scene import Scene
from ..core.styles import PROFILES, get_profile, textured_style
from ..creation import hero_library
from ..creation.construct import industrial_profile, pack_profile
from ..creation.hero import (
    DEFAULT_HERO_STYLE, MAX_HERO_BYTES, MAX_IMAGE_EDGE, AssetPlan, cloud_fit_candidates, fit_asset, verify_normalization,
)
from ..creation.hero_sanitize import SANITIZER_VERSION, sanitize_generated_glb
from ..creation.observe import Capture
from ..creation.restyle import current_style_spec
from ..delivery.textures import texture_manifest
from .author import _is_arch_uid, compile_spec, fixed_uids, spec_envelopes
from .edit_io import _atomic as _atomic
from .hero_concept import (
    VerifiedCapture, crop_pixels, is_non_focal_uid, render_mesh_concept, theme_hero_brief, verified_capture,
)
from .refine_gates import _locked_snapshot, _locked_unchanged, diagnose, regression

BUNDLED = Path(hero_library.__file__).parent
VERSION = 1
HARMONIZATION_VERSION = pack_profile(DEFAULT_HERO_STYLE)["harmonization_version"]
SEED = 8502
FALLBACK = "procedural_uv_fallback"
LOCAL = "local_library"
CLOUD = "cloud_concept_3d"
_UNSET = object()
_INDEX_ERRORS = (OSError, ValueError, KeyError, TypeError, IndexError, OverflowError)


def _single_view_provider(provider) -> bool:
    mesh = getattr(provider, "mesh_provider", provider)
    return getattr(mesh, "provider_id", None) in ("meshy", "tripo")


class HeroAssetProvider(Protocol):
    provider_id: str
    model_version: str

    def concept(self, crop_png: bytes, *, brief: str, seed: int) -> bytes: ...
    def image_to_3d(self, sheet_png: bytes, *, seed: int) -> bytes: ...


def _canonical(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def _palette(binding):
    mood = (binding.get("mood") or {}).get("palette_hex")
    for options in (mood if isinstance(mood, list) else [], [o.get("measured_color") for o in binding["objects"]]):
        colors = ["#"+s.lstrip("#").lower() for s in options
                  if isinstance(s, str) and re.fullmatch("#?[a-fA-F0-9]{6}", s)]
        if colors:
            return list(dict.fromkeys(colors))
    return ["#d9a565", "#ebb980", "#8a7067", "#689a83", "#a69ac3"]


def _kind(obj):
    labels = [obj.get("class"), obj.get("label"), obj["uid"]]
    for label in labels:
        text = re.sub("[^a-z]", "", str(label or "").lower())
        for kind, synonyms in (
            ("armchair", ("armchair", "easychair", "loungechair")),
            ("side_table", ("sidetable", "endtable", "nightstand", "cornertable")),
            ("sofa", ("sofa", "couch", "loveseat")), ("chair", ("chair",)),
            ("chest", ("chest", "trunk")), ("lamp", ("lamp",)), ("plant", ("plant", "palm", "fern")),
            ("table", ("table",)), ("cabinet", ("cabinet", "sideboard", "wardrobe")),
        ):
            if any(token in text for token in synonyms):
                return kind
    semantic = obj.get("class")
    return semantic if isinstance(semantic, str) and re.fullmatch("[a-z_]{1,32}", semantic) else "unknown"


def _color_targets(obj, parts):
    """Prefer observed color for the bound material and authored colors for secondary materials."""
    def color(row):
        for key in ("measured_color", "color_hex", "color"):
            value = row.get(key)
            if isinstance(value, str) and re.fullmatch("#?[0-9a-fA-F]{6}", value):
                return "#" + value.lstrip("#").lower()

    def family(name):
        return "fabric" if name in ("leather", "upholstery") else name

    # Rank broad parts above buttons, piping and other small repeated details.
    sizes = {}
    for part in parts:
        key = family(part.get("family"))
        shade = color(part)
        if key in ("fabric", "wood") and shade:
            dims = part.get("size", part.get("radii"))
            if "size" not in part and type(dims) in (int, float):
                dims = [dims] * 3
            if not isinstance(dims, (tuple, list)) or len(dims) != 3 or any(isinstance(d, bool) for d in dims):
                continue
            try:
                values = [float(d) for d in dims]
            except (TypeError, ValueError, OverflowError):
                continue
            size = math.prod(values)
            if not math.isfinite(size) or min(values) <= 0:
                continue
            if key not in sizes or size > sizes[key][0]:
                sizes[key] = size, shade
    targets = {k: shade for k, (_, shade) in sizes.items()}
    if measured := color(obj):
        kind = _kind(obj)
        primary = family(obj.get("material"))
        if primary in ("fabric", "wood"):
            targets[primary] = measured
        elif primary is None and kind in ("sofa", "armchair", "chair", "table", "side_table", "cabinet", "chest"):
            targets["fabric" if kind in ("sofa", "armchair") else "wood"] = measured
        if kind == "chair":
            targets.setdefault("fabric", measured)
    return targets


def procedural_plan(binding, spec=None):
    style = binding.get("style")
    profile = pack_profile(style if textured_style(style) else DEFAULT_HERO_STYLE)
    if "palette_hex" not in profile:
        profile["palette_hex"] = _palette(binding)
    parts = {g["uid"]: g["parts"] for g in (spec or {}).get("groups", [])}
    rows = {}
    for obj in binding["objects"]:
        uid = obj["uid"]
        if _is_arch_uid(uid):
            continue
        row = rows[uid] = dict(route=FALLBACK, asset_id=None, source_sha256=None, normalization=None,
                               palette_hex=profile["palette_hex"], fallback_reason=None, provider_crop_frames=[])
        if "hero_targets" in profile:
            # Retain the warm seat selection when rebuilding a v1 Endfield recipe.
            warm = {profile["hero_targets"]["warm"][0].lstrip("#"), "AD9270"}
            row["warm_upholstery"] = any(
                part.get("family") in ("leather", "fabric") and
                str(part.get("color")).lstrip("#").upper() in warm
                for part in parts.get(uid, ()))
        else:
            row["color_targets"] = _color_targets(obj, parts.get(uid, ()))
    return AssetPlan.freeze(dict(recipe_version=VERSION, **profile, assets=rows, provider_crop_frames=[]), {})


def _library_index(style, library=None):
    if library is None:
        name = get_profile(style).bundled_hero_library
        if not name:
            raise ValueError(f"No bundled hero library for {style}")
        return BUNDLED.parent / name / "index.json"
    path = Path(library)
    return path / "index.json" if path.is_dir() else path


def _library_style(index):
    path = index.resolve()
    return next((key for key, p in PROFILES.items()
                 if p.bundled_hero_library and path == _library_index(key).resolve()), None)


def _ranked(index, kind, target, style=DEFAULT_HERO_STYLE):
    data = parse(bounded_bytes(local_file(index.parent, index.name), 4 << 20))
    if data["version"] != 1 or not isinstance(data["assets"], list):
        raise ValueError("Invalid library index")
    ranked = []
    for row in data["assets"]:
        if (not isinstance(row, dict) or row.get("class") != kind
                or not isinstance(row.get("styles"), list) or style not in row["styles"]
                or not isinstance(row.get("id"), str) or not row["id"]):
            continue
        try:
            span = np.array(row["span_xyz"], float)
            if span.shape != (3,) or not np.isfinite(span).all() or min(span) <= 0:
                continue
            ratios = np.log(span/target)
            ranked.append((abs(ratios[0]-ratios[1])+abs(ratios[2]-ratios[1]), row["id"], row))
        except (ValueError, TypeError, KeyError, OverflowError):
            continue
    return [row for _,_,row in sorted(ranked, key=lambda item: item[:2])]


def _local(index, row):
    path = local_file(index.parent, row["file"])
    data = bounded_bytes(path, MAX_HERO_BYTES)
    if sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Asset digest mismatch")
    return data


def _anchors(obj, capture, frames=None):
    for i, x, y in crop_pixels(obj, capture):
        if frames is not None:
            frames.add(i)
        try:
            depth = capture.depth(i)
        except (KeyError, OSError, ValueError):
            continue
        z = depth[y,x]
        if np.isfinite(z) and z > 0:
            yield i, x, y, depth


def _visible_crops(obj, capture, frames=None):
    span = np.asarray(obj["span_xyz"], dtype=float)
    if span.shape != (3,) or not np.isfinite(span).all() or min(span) <= 0:
        return
    for i, x, y, depth in _anchors(obj, capture, frames):
        w, h = capture.sizes[i]
        z = depth[y,x]
        rx, ry = np.clip(.58*span[:2]*np.diag(capture.K[i])[:2]/z, 8, [.35*w,.35*h]).astype(int)
        region = np.s_[max(y-ry,0):y+ry, max(x-rx,0):x+rx]
        patch = capture.image(i)[region]
        if min(patch.shape[:2]) < 8 or patch.shape[:2] == (h,w):
            continue
        d = depth[region]
        visibility = np.mean(np.isfinite(d) & (d > 0) & (d >= z-.2*span[2]))
        if visibility >= .4:
            yield patch, visibility


def _crop(obj, observation, frames=None, *, capture=None):
    if capture is None:
        capture = Capture(observation["capture_dir"], load_sparse=False)
    best = None
    for patch, visibility in _visible_crops(obj, capture, frames):
        sharpness = cv2.Laplacian(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var()
        score = visibility**2 * (1+np.log1p(sharpness))
        if best is None or score > best[0]:
            best = score, patch
    if best is None:
        raise ValueError("No usable lifted crop")
    patch = best[1]
    edge = hero_providers.MAX_IMAGE_EDGE
    if max(patch.shape[:2]) > edge:
        image = Image.fromarray(patch)
        image.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        patch = np.asarray(image)
    ok, png = cv2.imencode(".png", patch[:, :, ::-1])
    return png.tobytes() if ok and 0 < png.nbytes <= hero_providers.MAX_BYTES else None


def _cached(cache, key, pinned=None, *, copy_to=None):
    if not re.fullmatch("[0-9a-f]{64}", key):
        raise ValueError("Invalid request digest")
    record = parse(bounded_bytes(local_file(cache, Path("requests")/key), 1 << 20))
    meta = record["request"]
    if sha256(_canonical(meta)).hexdigest() != key:
        raise ValueError("Changed cache request")
    if pinned is None and meta.get("sanitizer") != SANITIZER_VERSION:
        raise ValueError("Incompatible cached sanitizer version")
    hashes = record["hashes"]
    if hashes["crop"] != meta["crop"] or (pinned is not None and pinned != hashes):
        raise ValueError("Changed cache pins")
    for stage in ("crop", "sheet", "glb"):
        digest = hashes[stage]
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("Invalid cache digest")
        raw = bounded_bytes(local_file(cache, digest), MAX_HERO_BYTES)
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Corrupt cache bytes")
        if copy_to is not None:
            _atomic(copy_to / digest, raw)
    if copy_to is not None:
        # Reconstruct from verified fields only, never reopen the mutable record.
        _atomic(copy_to / "requests" / key, _canonical(dict(request=meta, hashes=hashes)))
    return raw, hashes


def _cloud(cache, obj, kind, observation, provider, frames, pin, style, *, theme=None, fallback_mesh=None,
           uid=None, verified: object | None = _UNSET):
    pending = None
    if pin and provider is None:
        key = pin["asset_id"]
        crop_source = pin.get("crop_source", "capture")
        raw, hashes = _cached(cache, key, pin["cache_hashes"])
    else:
        crop_source = "capture"
        try:
            if verified is _UNSET and ("calibration_sha256" in observation or theme is not None
                                       or fallback_mesh is not None):
                verified = verified_capture(observation, objects=[obj])
            if verified is _UNSET:  # Legacy unthemed creation without a recorded digest.
                crop = _crop(obj, observation, frames)
            elif isinstance(verified, VerifiedCapture):
                crop = _crop(obj, observation, frames, capture=verified)
            else:
                raise ValueError("Unverified capture")
            if crop is None:
                raise ValueError("Invalid crop PNG")
        except (KeyError, ValueError, TypeError, OSError, IndexError, OverflowError, cv2.error):
            if fallback_mesh is None:
                raise
            crop = render_mesh_concept(fallback_mesh)
            crop_source = "canonical_mesh"
        brief = theme_hero_brief(kind, style, theme, uid=uid, single_view=_single_view_provider(provider))
        request = dict(crop=sha256(crop).hexdigest(), style=style, brief=brief, seed=SEED,
                       provider=provider.provider_id, model=provider.model_version, recipe=VERSION,
                       sanitizer=SANITIZER_VERSION, materials=pack_profile(style)["material_version"], **{"class": kind})
        if theme is not None:
            request.update(theme_id=theme.id, theme_sha256=theme.spec_sha256)
        if crop_source != "capture":
            request["crop_source"] = crop_source
        config_fingerprint = getattr(provider, "config_fingerprint", None)
        if callable(config_fingerprint):
            request["config_sha256"] = sha256(_canonical(config_fingerprint())).hexdigest()
        key = sha256(_canonical(request)).hexdigest()
        if pin and key == pin["asset_id"]:
            raw, hashes = _cached(cache, key, pin["cache_hashes"])
        elif local_file(cache, Path("requests")/key, writing=True).exists():
            raw, hashes = _cached(cache, key)
        else:
            sheet = provider.concept(crop, brief=brief, seed=SEED)
            if not isinstance(sheet, bytes) or len(sheet) > MAX_HERO_BYTES:
                raise ValueError("Invalid concept sheet")
            with Image.open(BytesIO(sheet), formats=["PNG"]) as image:
                if max(image.size) > MAX_IMAGE_EDGE:
                    raise ValueError("Oversized concept sheet")
                image.load()
            raw = sanitize_generated_glb(provider.image_to_3d(sheet, seed=SEED),
                                         front=getattr(provider, "default_front", "-Z"))
            blobs = dict(crop=crop, sheet=sheet, glb=raw)
            hashes = {k: sha256(data).hexdigest() for k,data in blobs.items()}
            pending = (blobs, request)
    decision = dict(asset_id=key, cache_hashes=hashes, route=CLOUD)
    if crop_source != "capture":
        decision["crop_source"] = crop_source
    return raw, decision, pending


def _publish(cache, decision, pending):
    """Publish only after mesh, texture, fit and scene validation. The index goes last."""
    blobs, request = pending
    hashes = decision["cache_hashes"]
    key = decision["asset_id"]
    if key != sha256(_canonical(request)).hexdigest():
        raise ValueError("Invalid cache request key")
    record = local_file(cache, Path("requests") / key, writing=True)
    paths = {stage: local_file(cache, hashes[stage], writing=True) for stage in blobs}
    for stage, data in blobs.items():
        _atomic(paths[stage], data)
    _atomic(record, _canonical(dict(request=request, hashes=hashes)))


def _envelope(instance):
    pose = np.linalg.inv(instance.transform)
    points = instance.world_mesh().apply_transform(pose).vertices
    lo, hi = points.min(0), points.max(0)
    offset = (lo+hi)*.5
    offset[1] = lo[1]
    return hi-lo, offset


def _audit(diag):
    return {k: diag[k] for k in ("geometry_sha256", "collisions", "attachment_exemptions",
                                 "relation_failures", "missing_bound", "route_reachable", "probe_ok")}


def _has_local_fit(index, kind, target, style):
    try:
        candidates = _ranked(index, kind, target, style)
    except _INDEX_ERRORS:
        return False
    for entry in candidates:
        try:
            fit_asset(_local(index, entry), target, entry=entry)
            return True
        except Exception:
            # As in resolve_asset_plan, a broken asset only disqualifies that entry.
            continue
    return False


def select_focal_uids(binding: dict, scene: Scene, observation: dict, limit: int, *,
                      hero_library: Path | None = None) -> list[str]:
    """Choose large, observable props with no fitting local hero, before any provider call."""
    style = binding.get("style", DEFAULT_HERO_STYLE)
    if limit <= 0 or not get_profile(style).cloud_heroes or not observation.get("capture_dir"):
        return []
    index = _library_index(style, hero_library)
    capture = Capture(observation["capture_dir"], load_sparse=False)
    candidates = {}
    fixed = fixed_uids(scene.instances, binding)
    for obj in binding["objects"]:
        uid = obj["uid"]
        if (uid not in scene.instances or uid in fixed or _is_arch_uid(uid)
                or is_non_focal_uid(uid, _kind(obj)) or not obj.get("lifted_anchors")):
            continue
        target = _envelope(scene.instances[uid])[0]
        if np.isfinite(target).all() and min(target) > 0:
            candidates[uid] = obj, target
    selected = []
    for uid in sorted(candidates, key=lambda u: (-math.prod(candidates[u][1]), u)):
        obj, target = candidates[uid]
        if _has_local_fit(index, _kind(obj), target, style):
            continue
        try:
            if _crop(obj, observation, capture=capture) is None:
                continue
        except (KeyError, ValueError, TypeError, OSError, IndexError, OverflowError, cv2.error):
            continue
        selected.append(uid)
        if len(selected) == limit:
            break
    return selected


def explicit_cloud_uids(cloud_uids):
    if (not isinstance(cloud_uids, Collection) or isinstance(cloud_uids, (str, bytes, bytearray, Mapping))
            or any(not isinstance(uid, str) or not uid.strip() for uid in cloud_uids)):
        raise ValueError("cloud_uids must be an explicit collection of non-empty UID strings")
    return set(cloud_uids)


def resolve_asset_plan(spec, scene_dir, observation, binding, work_dir, *, hero_library=None,
                       hero_provider=None, cloud_uids=(), hero_cache=None, resume=False, theme=None, persist=True):
    """Validate one substitution at a time against the procedural reference and accepted scene."""
    allow = explicit_cloud_uids(cloud_uids)
    work = local_path(work_dir)
    cache = Path(hero_cache) if hero_cache else work/"hero_cache"
    path = local_file(work, "asset_plan.json", writing=True)
    style = binding.get("style", DEFAULT_HERO_STYLE)
    profile = get_profile(style)
    index = _library_index(style, hero_library)
    data = procedural_plan(binding, spec).data
    reference = Scene.load(scene_dir)
    allow = (allow & reference.instances.keys()) - fixed_uids(reference.instances, binding)
    baseline = current = diagnose(scene_dir, observation, binding, style, reference=reference)
    locked = _locked_snapshot(reference, set(baseline["locked"]))
    data["reference"] = _audit(baseline)
    data["binding_sha256"] = sha256(_canonical(binding)).hexdigest()
    if theme is not None:
        data.update(style_spec_sha256=theme.spec_sha256, theme_id=theme.id)
    prior = {}
    if resume and path.is_file():
        old = read(path)
        if (old.get("binding_sha256") == data["binding_sha256"] and old.get("recipe_version") == VERSION
                and old.get("material_version") == data["material_version"]
                and old.get("style") == data.get("style")
                and old.get("style_spec_sha256") == data.get("style_spec_sha256")
                and old.get("harmonization_version") == data["harmonization_version"]):
            prior = old["assets"]
    objects = {o["uid"]: o for o in binding["objects"]}
    env_by_uid = spec_envelopes(spec, binding, style) if isinstance(spec, dict) and spec.get("groups") else {}
    sources = {}
    verified = _UNSET
    for uid, row in data["assets"].items():
        old_row = prior.get(uid, {})
        frames = set(old_row.get("provider_crop_frames", []))
        if uid not in reference.instances:
            row["provider_crop_frames"] = sorted(frames)
            row["fallback_reason"] = "Missing procedural reference"
            continue
        obj = objects[uid]
        kind = _kind(obj)
        target, offset = env_by_uid[uid] if uid in env_by_uid else _envelope(reference.instances[uid])
        row["target_span_xyz"] = target.tolist()
        reasons = []

        def accept(raw, decision, entry=None, pending=None):
            nonlocal current
            allow_uniform = entry is None and decision.get("route") == CLOUD
            cands = (cloud_fit_candidates(raw, target, offset) if allow_uniform
                     else (fit_asset(raw, target, entry=entry, offset=offset),))
            last_exc = ValueError("No valid hero normalization candidate")
            for normalization in cands:
                try:
                    trial = dict(row, **decision, normalization=normalization, source_sha256=sha256(raw).hexdigest())
                    plan = AssetPlan.freeze(dict(data, assets={**data["assets"], uid: trial}), {**sources, uid: raw})
                    with TemporaryDirectory(prefix="scenon-hero-") as tmp:
                        scene = compile_spec(spec, Path(tmp), binding, style, asset_plan=plan)
                        candidate = Scene.load(scene)
                        ok, why = _locked_unchanged(locked, candidate)
                        if not ok or candidate.instances.keys() != reference.instances.keys():
                            raise ValueError(why or "Changed object IDs")
                        texture_manifest(scene/"world.glb", read(scene/"world.json"))
                        diag = diagnose(scene, observation, binding, style, reference=reference)
                        why = regression(current, diag, baseline)
                        if why:
                            raise ValueError(why)
                    if pending:
                        _publish(cache, decision, pending)
                    sources[uid] = raw
                    row.update(trial)
                    current = diag
                    return
                except Exception as exc:
                    last_exc = exc
            raise last_exc

        pin = old_row if old_row.get("route") == CLOUD else None
        if profile.cloud_heroes and ((pin and hero_provider is None) or (hero_provider is not None and uid in allow)):
            try:
                if (hero_provider is not None and verified is _UNSET
                        and ("calibration_sha256" in observation or theme is not None)):
                    verified = verified_capture(observation, objects=(objects[u] for u in allow & objects.keys()))
                raw, decision, pending = _cloud(cache, obj, kind, observation, hero_provider, frames, pin, style,
                                                theme=theme, uid=uid, verified=verified)
                accept(raw, decision, pending=pending)
            except Exception as exc:
                # Provider exceptions may contain credentials. Never serialize their text.
                reasons.append("Cloud rejected or cache unavailable ("+type(exc).__name__+")")
        if uid not in sources:
            try:
                candidates = _ranked(index, kind, target, style)
            except _INDEX_ERRORS:
                candidates = []
                reasons.append("Missing or invalid library index")
            for entry in candidates:
                try:
                    raw = _local(index, entry)
                    decision = dict(asset_id=entry["id"], route=LOCAL)
                    accept(raw, decision, entry)
                    break
                except Exception as exc:
                    reasons.append(f"{entry['id']}: {exc}")
            if not candidates:
                reasons.append("No matching local asset")
        row.update(provider_crop_frames=sorted(frames), fallback_reason="; ".join(reasons) or None)
    data["provider_crop_frames"] = sorted({i for row in data["assets"].values() for i in row["provider_crop_frames"]})
    data["accepted"] = _audit(current)
    plan = AssetPlan.freeze(data, sources)
    if persist:
        _atomic(path, plan.document)
    return plan


def _pin_library_style(pin, source_style):
    # Older Endfield checkpoints explicitly remapped Genshin charts.
    if source_style == "endfield" and pin.get("industrial_override") is True:
        return "genshin"
    return pin.get("library_style", source_style)


def replay_asset_plan(source_plan: dict, spec: dict, binding: dict, *,
                      source_style: str, target_style: str, hero_cache=None) -> AssetPlan:
    """Verify pinned bundled or cached bytes offline. No substitution or generation."""
    original = dict(binding, style=source_style)
    if (source_plan.get("recipe_version") != VERSION or source_plan.get("style", "genshin") != source_style
            or source_plan.get("binding_sha256") != sha256(_canonical(original)).hexdigest()):
        raise ValueError("Asset plan does not match the source binding or recipe")
    target = dict(binding, style=target_style)
    data = procedural_plan(target, spec).data
    data["style"] = target_style
    data["binding_sha256"] = sha256(_canonical(target)).hexdigest()
    if source_plan["assets"].keys() != data["assets"].keys():
        raise ValueError("Incomplete asset plan UID inventory")
    objects = {o["uid"]: o for o in binding["objects"]}
    has_heroes = any(p.get("route") != FALLBACK for p in source_plan["assets"].values())
    envelopes = None
    if has_heroes:
        if not isinstance(spec, dict) or not spec.get("groups"):
            raise ValueError("Offline replay of hero assets requires spec geometry")
        envelopes = spec_envelopes(spec, binding, source_style)
    sources = {}
    for uid, pin in source_plan["assets"].items():
        row = data["assets"][uid]
        if pin["route"] == FALLBACK:
            if any(pin.get(k) is not None for k in ("asset_id", "normalization", "source_sha256")):
                raise ValueError(f"Inconsistent procedural fallback on {uid}")
            row["fallback_reason"] = pin.get("fallback_reason")
            continue
        entry = None
        if pin["route"] == CLOUD:
            if hero_cache is None or not Path(hero_cache).is_dir():
                raise ValueError(f"Offline replay of cloud asset {uid} requires hero_cache")
            if not isinstance(pin.get("cache_hashes"), dict):
                raise ValueError(f"Missing cache pins for {uid}")
            raw, hashes = _cached(Path(hero_cache), pin["asset_id"], pin["cache_hashes"])
            if sha256(raw).hexdigest() != pin["source_sha256"]:
                raise ValueError(f"Changed cloud asset for {uid}")
            row.update(cache_hashes=hashes, provider_crop_frames=pin.get("provider_crop_frames", []))
            if "crop_source" in pin:
                row["crop_source"] = pin["crop_source"]
        elif pin["route"] == LOCAL:
            library_style = _pin_library_style(pin, source_style)
            if not isinstance(library_style, str) or not textured_style(library_style):
                raise ValueError(f"Unknown bundled hero style for {uid}")
            index = _library_index(library_style)
            candidates = _ranked(index, _kind(objects[uid]), np.asarray(pin["target_span_xyz"], float), library_style)
            matches = [e for e in candidates if e["id"] == pin["asset_id"] and e["sha256"] == pin["source_sha256"]]
            if len(matches) != 1:
                raise ValueError(f"Missing or changed bundled hero for {uid}")
            entry = matches[0]
            raw = _local(index, entry)
            if library_style != target_style:
                row["library_style"] = library_style
            if target_style == "endfield" and _library_style(index) == "genshin":
                row["industrial_override"] = True
        else:
            raise ValueError(f"Unknown asset route for {uid}")
        if uid not in envelopes:
            raise ValueError(f"Missing spec envelope for {uid}")
        expected_target, expected_offset = envelopes[uid]
        verify_normalization(raw, pin, entry=entry, expected_target=expected_target, expected_offset=expected_offset)
        sources[uid] = raw
        row.update({k: pin[k] for k in ("route", "asset_id", "normalization", "source_sha256", "target_span_xyz")})
    data["provider_crop_frames"] = source_plan.get("provider_crop_frames", [])
    if theme := current_style_spec(target_style):
        data["theme_id"] = theme.id
    elif (source_style == target_style and (sources or "theme_id" in source_plan)
          or any(row["route"] == CLOUD for row in data["assets"].values())):
        # Older pins may carry only the spec digest. A procedural palette alone is not a pin.
        data.update({k: source_plan[k] for k in ("theme_id", "style_spec_sha256", "theme_sha256") if k in source_plan})
    # A same-style theme still needs the target palette. All source pins and
    # placements have already been verified above, including on this path.
    if (source_style == target_style and source_plan.get("material_version") == data["material_version"]
            and "style_spec_sha256" not in source_plan and "style_spec_sha256" not in data):
        data = source_plan
    return AssetPlan.freeze(data, sources)
