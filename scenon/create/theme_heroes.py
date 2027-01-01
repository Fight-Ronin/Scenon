"""Opt-in silhouette replacements on top of a verified Creation checkpoint."""
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from ..core.json_io import read
from ..core.paths import local_file
from ..core.scene import Scene
from ..core.styles import get_profile
from ..creation.hero import DEFAULT_HERO_STYLE, AssetPlan, fit_asset
from ..creation.restyle import assert_geometry_preserved
from ..delivery.textures import texture_manifest
from . import assets
from .author import FIXED_ROLES, _is_arch_uid, compile_spec, spec_envelopes
from .compile import build_delivery_settings
from .hero_concept import render_mesh_concept, theme_hero_brief, verified_capture
from .refine_gates import _locked_snapshot, _locked_unchanged, diagnose, regression


def select_theme_focal_uids(binding, scene, observation, limit, *, theme=None, replace_library=False,
                            hero_library=None, locked=()) -> list[str]:
    """A mesh view can stand in for missing capture data, including on archived checkpoints."""
    limit = min(12, max(0, limit))
    if not limit:
        return []
    style = theme.base_style if theme else binding.get("style", DEFAULT_HERO_STYLE)
    index = None
    if not replace_library and (hero_library is not None or get_profile(style).bundled_hero_library):
        index = assets._library_index(style, hero_library)
    candidates = {}
    for obj in binding["objects"]:
        uid = obj["uid"]
        if (uid in locked or obj.get("role") in FIXED_ROLES or _is_arch_uid(uid)
                or uid not in scene.instances):
            continue
        span, _ = assets._envelope(scene.instances[uid])
        if np.isfinite(span).all() and min(span) > 0:
            candidates[uid] = span, obj
    selected = []
    for uid in sorted(candidates, key=lambda u: (-np.prod(candidates[u][0]), u)):
        span, obj = candidates[uid]
        if index is not None and assets._has_local_fit(index, assets._kind(obj), span, style):
            continue
        selected.append(uid)
        if len(selected) == limit:
            break
    return selected


def check_hero_geometry(reference, scene, replaced, locked):
    """Only a replacement's triangles and derived bounds pivot may differ."""
    if reference.instances.keys() != scene.instances.keys() or not set(replaced) <= reference.instances.keys():
        raise ValueError("Changed Creation group IDs")
    ok, reason = _locked_unchanged(locked, scene)
    if not ok or set(replaced).intersection(locked):
        raise ValueError(reason or "Locked hero replacement")
    for uid in replaced:
        a, b = reference.instances[uid], scene.instances[uid]
        if ((a.collision, a.shadow) != (b.collision, b.shadow)
                or not np.allclose(a.transform, b.transform, atol=1e-6, rtol=0)):
            raise ValueError(f"Changed transform or flags on {uid}")

    def unchanged(source):
        return Scene(instances={u: obj for u, obj in source.instances.items() if u not in replaced})

    assert_geometry_preserved(unchanged(reference), unchanged(scene))


def check_restyle_diagnostics(current, after, baseline):
    reason = regression(current, after, baseline)
    if reason:
        raise ValueError(reason)
    if after["missing_bound"] or not after["route_reachable"] or not after["probe_ok"]:
        raise ValueError("Restyle requires complete bound geometry, a strict walk and a valid edit probe")
    if set(map(tuple, after["attachment_exemptions"])) - set(map(tuple, baseline["attachment_exemptions"])):
        raise ValueError("Introduced attachment exemption")


def check_replay_contract(baseline, settings, archived=None):
    for key in ("player", "routes", "locked", "editable", "relations", "probe"):
        if baseline[key] != settings[key] or (archived is not None and archived.get(key) != baseline[key]):
            raise ValueError(f"Changed strict replay contract for {key}")


def check_theme_provider(theme, hero_provider):
    if theme is not None and hero_provider is not None and not getattr(hero_provider, "supports_brief", False):
        name = getattr(hero_provider, "provider_id", type(hero_provider).__name__)
        raise ValueError(f"Provider {name!r} is reconstruction-only and does not accept a theme brief; "
                         "use 'command' or an 'http' provider with a concept endpoint")


def restyle_hero_plan(source_plan, spec, reference_dir, observation, binding, work_dir, *,
                      source_style, target_style, theme=None, hero_provider=None, cloud_uids=(),
                      cloud_heroes=0, replace_library=False, hero_cache=None) -> AssetPlan:
    """Replay every pin before authorizing generation. Commit only individually verified swaps."""
    check_theme_provider(theme, hero_provider)
    cache = Path(hero_cache) if hero_cache else Path(work_dir) / "hero_cache"
    target_binding = dict(binding, style=target_style)
    base = (assets.replay_asset_plan(source_plan, spec, binding, source_style=source_style,
                                    target_style=target_style, hero_cache=cache)
            if source_plan is not None else assets.procedural_plan(target_binding, spec))
    if hero_provider is None:
        return base
    data, sources = base.data, dict(base.sources)
    data["binding_sha256"] = sha256(assets._canonical(target_binding)).hexdigest()
    data["replaced_uids"] = []
    if theme is not None:
        data.update(theme_id=theme.id, theme_sha256=theme.spec_sha256, style_spec_sha256=theme.spec_sha256)
    reference = Scene.load(reference_dir)
    baseline = current = diagnose(reference_dir, observation, binding, source_style,
                                  reference=reference, strict_route=True)
    locked = _locked_snapshot(reference, set(baseline["locked"]))
    rows = data["assets"]
    objects = {o["uid"]: o for o in binding["objects"]}
    if cloud_uids:
        targets = assets.explicit_cloud_uids(cloud_uids)
    else:
        excluded = set(locked)
        if not replace_library:
            excluded.update(uid for uid, row in rows.items() if row["route"] == assets.LOCAL)
        targets = set(select_theme_focal_uids(target_binding, reference, observation, cloud_heroes,
                                              theme=theme, replace_library=replace_library, locked=excluded))
    targets = (targets & rows.keys() & reference.instances.keys()) - locked.keys()
    if not targets:
        return AssetPlan.freeze(data, sources)

    # Match attachments against an independent export in target material order.
    # The full triangle gate first proves this export is the original geometry.
    with TemporaryDirectory(prefix="scenon-hero-base-") as tmp:
        root = compile_spec(spec, Path(tmp), target_binding, target_style, asset_plan=base)
        attachment_reference = Scene.load(root)
        assert_geometry_preserved(reference, attachment_reference)
        archive_path = local_file(work_dir, "delivery_settings.json", writing=True)
        archived = read(archive_path) if archive_path.exists() else None
        contract = read(build_delivery_settings(reference_dir, observation, binding, source_style, Path(tmp),
                                                strict_route=True, archived_views=(archived or {}).get("views")))
        if archived is not None:
            check_replay_contract(contract, archived)
    data["reference"] = assets._audit(baseline)
    exposed = set(data.get("provider_crop_frames", []))
    verified = verified_capture(observation, objects=(objects[u] for u in targets))
    env_by_uid = spec_envelopes(spec, binding, source_style) if isinstance(spec, dict) and spec.get("groups") else {}
    for uid in sorted(targets):
        obj, row = objects[uid], rows[uid]
        frames = set(row.get("provider_crop_frames", []))
        try:
            instance = reference.instances[uid]
            target, offset = env_by_uid[uid] if uid in env_by_uid else assets._envelope(instance)
            raw, decision, pending = assets._cloud(
                cache, obj, assets._kind(obj), observation, hero_provider, frames, pin=None, style=target_style,
                theme=theme, fallback_mesh=instance.world_mesh(), uid=uid, verified=verified)
            fit = fit_asset(raw, target, offset=offset)
            trial = dict(row, **decision, normalization=fit, target_span_xyz=target.tolist(),
                         source_sha256=sha256(raw).hexdigest(), fallback_reason=None)
            trial.pop("industrial_override", None)
            trial.pop("library_style", None)
            if "crop_source" not in decision:
                trial.pop("crop_source", None)
            plan = AssetPlan.freeze(dict(data, assets={**rows, uid: trial}), {**sources, uid: raw})
            with TemporaryDirectory(prefix="scenon-hero-trial-") as tmp:
                root = compile_spec(spec, Path(tmp), target_binding, target_style, asset_plan=plan)
                candidate = Scene.load(root)
                check_hero_geometry(reference, candidate, [*data["replaced_uids"], uid], locked)
                texture_manifest(root/"world.glb", read(root/"world.json"))
                diag = diagnose(root, observation, target_binding, target_style, reference=reference,
                                attachment_reference=attachment_reference, strict_route=True)
                check_restyle_diagnostics(current, diag, baseline)
                settings = read(build_delivery_settings(root, observation, target_binding, target_style,
                                                        Path(tmp), strict_route=True, archived_views=contract["views"]))
                check_replay_contract(contract, settings)
            if pending:
                assets._publish(cache, decision, pending)
            sources[uid], rows[uid], current = raw, trial, diag
            data["replaced_uids"].append(uid)
        except Exception as exc:
            # Provider messages can contain credentials, paths or command arguments.
            name = type(exc).__name__
            row["fallback_reason"] = name if re.fullmatch(r"[a-zA-Z_]\w{0,63}", name, re.ASCII) else "Exception"
        rows[uid]["provider_crop_frames"] = sorted(frames)
        exposed.update(frames)
    data.update(accepted=assets._audit(current), provider_crop_frames=sorted(exposed))
    return AssetPlan.freeze(data, sources)
