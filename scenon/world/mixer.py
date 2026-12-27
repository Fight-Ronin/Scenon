"""Mix an art direction into a standalone, editable world design."""
from copy import deepcopy

from .direction import checked
from .form import adapt
from .look import apply
from .validation import validate


def _styled_assets(room, active, items, profile, geometry, material):
    assets = room["assets"]
    names = {n["asset"] for n in active}
    # A locked fixed instance should not block reshaping a movable copy.
    working = dict(assets={k: v for k, v in assets.items() if k in names}, instances=active)
    if geometry:
        working, _ = adapt(working, items, dict(profile, strength=geometry))
    if material:
        working, _, _ = apply(working, {"lights": []}, dict(profile, strength=material))

    return working["assets"]


def _style_room(room, items, profile, geometry, material, locked):
    """Style only active nodes, then split shared prototypes that actually changed."""
    assets = room["assets"]
    nodes = room["instances"]
    active = [n for n in nodes if n["id"] not in locked]
    updated = _styled_assets(room, active, items, profile, geometry, material)
    used = {key.lower() for key in assets}
    originals = {}
    for node in nodes:
        if node["id"] not in locked:
            continue
        key = node["asset"]
        if key not in updated or updated[key] == assets[key]:
            continue
        if key not in originals:
            # Reserve space for a suffix even on a maximum-length asset ID.
            name, i = key, 1
            while name.lower() in used:
                name = f"{key[:50]}_locked{i}"
                i += 1
            used.add(name.lower())
            originals[key] = name
            assets[name] = assets[key]
        node["asset"] = originals[key]
    assets.update(updated)


def mix(doc, profile, geometry, material, lighting, locked):
    """Apply independent [0,1] controls. Locks protect instances from all but lighting."""
    validate(doc)
    checked(profile)
    for name, value in (("geometry", geometry), ("material", material), ("lighting", lighting)):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f"Expected {name} in [0,1]")
    ids = {n["id"] for n in doc["room"]["instances"]}
    if (not isinstance(locked, list) or not all(isinstance(uid, str) and uid in ids for uid in locked)
            or len(set(locked)) != len(locked)):
        raise ValueError("locked must list unique existing instance IDs")

    result = deepcopy(doc)
    room, rig = result["room"], result["rig"]
    frozen = set(locked)
    if geometry or material:
        _style_room(room, result["items"], profile, geometry, material, frozen)
    if material:
        # Imported effective designs can already contain per-instance patterns.
        local = rig.pop("local_ornaments", {})
        kept = {uid: pattern for uid, pattern in local.items() if uid in frozen}
        if kept:
            rig["local_ornaments"] = kept
        rig["ornament"] = dict(tile=deepcopy(profile["tile"]), strength=material,
                               tint=profile["glow"], fill=profile["fill"])
    if frozen and "ornament" in rig and (geometry or material or lighting):
        art = rig["ornament"]
        art["exclude"] = sorted(frozen.union(art.get("exclude", [])))

    if lighting:
        _, lights, _ = apply({"assets": {}}, rig, dict(profile, strength=lighting))
        rig["lights"] = lights["lights"]

    # Legacy designs take ambient light from ornament. Override that fallback
    # only when the two channels differ, preserving the original wire format.
    if lighting or material:
        if lighting == material:
            rig.pop("ambient", None)
        elif lighting:
            rig["ambient"] = dict(fill=profile["fill"], strength=lighting)
        else:
            base = doc["rig"].get("ambient", doc["rig"].get("ornament", {}))
            rig["ambient"] = dict(fill=base.get("fill", profile["fill"]), strength=base.get("strength", 0))

    validate(result)
    return result


def _validate_layers(layers, ids):
    if not isinstance(layers, list):
        raise ValueError("Expected a list of local layers")
    remaining = set(ids)
    for layer in layers:
        if not isinstance(layer, dict) or set(layer) != {"ids", "profile", "geometry", "material"}:
            raise ValueError("Expected ids, profile, geometry and material")
        selected = layer["ids"]
        if not isinstance(selected, list) or not selected:
            raise ValueError("Expected nonempty local selection")
        for uid in selected:
            if not isinstance(uid, str) or uid not in remaining:
                raise ValueError("Local IDs must exist and be unique across layers")
            remaining.remove(uid)
        checked(layer["profile"])
        for key in ("geometry", "material"):
            value = layer[key]
            if type(value) not in (int, float) or not 0 <= value <= 1:
                raise ValueError(f"Expected {key} in [0,1]")


def _assign_variants(room, replacements):
    """Keep each original asset name for its untouched users. Split only distinct variants."""
    assets = room["assets"]
    used = {name.lower() for name in assets}
    groups = {}
    for node in room["instances"]:
        groups.setdefault(node["asset"], []).append(node)
    for key, nodes in groups.items():
        before = assets[key]
        variants = [key] if any(replacements.get(n["id"], before) == before for n in nodes) else []
        for node in nodes:
            if node["id"] not in replacements:
                continue
            asset = replacements[node["id"]]
            name = next((k for k in variants if assets[k] == asset), None)
            if name is None:
                name = key
                if variants:
                    i = len(variants)
                    while name.lower() in used:
                        name = f"{key[:50]}_local{i}"
                        i += 1
                    used.add(name.lower())
                assets[name] = deepcopy(asset)
                variants.append(name)
            node["asset"] = name


def _global_pattern(rig, uid, asset):
    """Legacy global patterns are restricted to matte finishes at bake time."""
    art = rig.get("ornament")
    if art and uid not in art.get("exclude", []) and asset.get("surface", {}).get("roughness", .85) >= .8:
        return {k: art[k] for k in ("tile", "tint", "strength")}
    return None


def apply_local(original, base, layers):
    """Recompute disjoint selections from the source, preserving everything else in base."""
    validate(original)
    validate(base)
    source = original["room"]
    nodes = {n["id"]: n for n in source["instances"]}
    if nodes.keys() != {n["id"] for n in base["room"]["instances"]} or original["items"] != base["items"]:
        raise ValueError("Local edits require matching original and base instances")
    _validate_layers(layers, nodes)
    result = deepcopy(base)
    if not layers:
        return result
    rig = result["rig"]
    local = rig.get("local_ornaments", {})
    replacements = {}
    for layer in layers:
        active = [nodes[uid] for uid in layer["ids"]]
        profile, material = layer["profile"], layer["material"]
        updated = _styled_assets(source, active, original["items"], profile, layer["geometry"], material)
        for node in active:
            uid = node["id"]
            asset = updated[node["asset"]]
            replacements[uid] = asset
            if uid in original["items"]:
                continue
            if material:
                pattern = dict(tile=profile["tile"], tint=profile["glow"], strength=material)
            else:
                old = original["rig"]
                pattern = old.get("local_ornaments", {}).get(uid, _global_pattern(old, uid, asset))
            if pattern == _global_pattern(rig, uid, asset):
                local.pop(uid, None)
            else:
                # Null suppresses a global pattern when a wall returns to its original paint.
                local[uid] = deepcopy(pattern)
    if local:
        rig["local_ornaments"] = local
    else:
        rig.pop("local_ornaments", None)
    _assign_variants(result["room"], replacements)
    validate(result)
    return result
