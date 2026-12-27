"""Material-only translation and winding-sensitive checks for accepted Creation meshes."""
from copy import deepcopy
import re

import numpy as np
from scipy.sparse.csgraph import maximum_bipartite_matching
from scipy.spatial import cKDTree

from ..core.scene import Scene
from ..core.styles import get_profile
from ..style.color import hex_to_linear_rgb
from ..style.packs import get_pack
from .construct import FAMILIES


TO_ENDFIELD = {
    "oak_planks": "ribbed_deck", "warm_plaster": "modular_panel",
    "hearth_stone": "cast_concrete", "woven_rug": "carbon_weave",
    "linen_fabric": "carbon_weave", "painted_wood": "anodized_slate",
    "foliage_cluster": "synthetic_moss", "glazed_ceramic": "ceramic_panel",
    "brushed_brass": "brushed_titanium",
}
TO_GENSHIN = {
    "cast_concrete": "hearth_stone", "modular_panel": "warm_plaster",
    "ribbed_deck": "oak_planks", "carbon_weave": "linen_fabric",
    "brushed_titanium": "brushed_brass", "anodized_slate": "painted_wood",
    "technical_polymer": None, "ceramic_panel": "glazed_ceramic",
    "synthetic_moss": "foliage_cluster",
}


def _translate(key, family, uid, obj, target):
    role = uid.lower()
    if key is None:
        return "technical_polymer" if family == "leather" and target == "endfield" else None
    if target == "endfield":
        if family == "fabric" and re.fullmatch(r"(floor|floorslab|ground)_?\d*", role):
            return "ribbed_deck"
        if key == "oak_planks" and re.search(
                "furniture|beam|trim|table|chair|cabinet|mantel|case|stand|sideboard|chest|shelf|desk|bench|sofa", role):
            return "anodized_slate"
        if key == "warm_plaster" and re.search("ceiling|masonry|brick|fireplace|hearth|stone", role):
            return "cast_concrete"
        if (key == "linen_fabric" and re.search("sofa|couch|chair|cushion|seat|upholster|bench", role)
                and not re.search("rug|carpet|curtain|cloth|drape", role)):
            return "technical_polymer"
        return TO_ENDFIELD[key]
    if key == "carbon_weave" and re.search("rug|carpet|tapestr", role):
        return "woven_rug"
    if key == "cast_concrete" and re.search("ceiling|wall", role) and not re.search("stone|brick|masonry", role):
        return "warm_plaster"
    if key == "technical_polymer" and obj.get("material") in ("fabric", "upholstery"):
        return "linen_fabric"
    return TO_GENSHIN[key]


def translate_spec(spec: dict, source_style: str, target_style: str, binding: dict) -> dict:
    """Translate semantics before export. Endfield.finish needs the original per-prop pigments."""
    source, target = get_pack(source_style), get_pack(target_style)
    result = deepcopy(spec)
    objects = {o["uid"]: o for o in binding["objects"]}
    swatches = (binding.get("mood") or {}).get("palette_hex") or []
    palette = sorted((s for s in swatches if isinstance(s, str) and re.fullmatch("#?[a-fA-F0-9]{6}", s)),
                     key=lambda s: hex_to_linear_rgb(s) @ [.2126, .7152, .0722])
    for group in result["groups"]:
        uid = group["uid"]
        obj = objects.get(uid, {})
        if source_style != target_style:
            group.setdefault("pattern", get_profile(source_style).default_pattern)
        for part in group["parts"]:
            family = str(part.get("family", "matte")).lower()
            if family not in FAMILIES:
                family = "matte"
            explicit = part.get("material_id")
            if source:
                key = source.resolve(explicit, family, uid)
                if key:
                    family = source.RECIPES[key][0]
                elif family == "matte":
                    family = "unlit"
            elif explicit is not None:
                raise ValueError(f"Unknown material_id {explicit!r} on {uid}")
            if source_style == target_style:
                continue
            part.pop("material_id", None)
            if target:
                key = (_translate(key, family, uid, obj, target_style) if source
                       else target.resolve(None, family, uid))
                if key:
                    family = target.RECIPES[key][0]
                    part["material_id"] = target.resolve(key, family, uid)
            part["family"] = family
            if target_style == "genshin" and family not in ("unlit", "emissive", "glass"):
                shade = obj.get("measured_color") if obj.get("material") in (None, family) else None
                if not shade and source and palette:
                    # Keep plaster and glazed finishes light even when the second binding swatch is dark wood.
                    if key in ("warm_plaster", "glazed_ceramic", "brushed_brass", "linen_fabric"):
                        shade = palette[-1]
                    else:
                        shade = palette[0] if family in ("wood", "leather") else palette[len(palette)//2]
                if isinstance(shade, str) and re.fullmatch("#?[a-fA-F0-9]{6}", shade):
                    part["color"] = shade
    return result


def _canonical(triangles):
    # Cyclic rotations preserve the front face. Reflections do not.
    start = np.lexsort(triangles.transpose(2, 0, 1)[::-1])[:, 0]
    rows = triangles[np.arange(len(start))[:, None], (start[:, None] + np.arange(3)) % 3].reshape(-1, 9)
    return rows[np.lexsort(rows.T[::-1])]


def _same_triangles(a, b, atol):
    if a.shape != b.shape:
        return False
    if np.allclose(_canonical(a), _canonical(b), rtol=0, atol=atol):
        return True
    # A tiny perturbation can change sort order. Match one-to-one, including duplicates.
    tree = cKDTree(b.reshape(-1, 9))
    edges = 0
    for i in range(3):
        rotated = cKDTree(np.roll(a, i, axis=1).reshape(-1, 9))
        matches = rotated.sparse_distance_matrix(tree, atol, p=np.inf, output_type="coo_matrix")
        matches.data[:] = 1
        edges = edges + matches.tocsr()
    return np.all(maximum_bipartite_matching(edges) >= 0)


def assert_geometry_preserved(source: Scene, target: Scene, *, atol: float = 1e-6) -> None:
    if source.instances.keys() != target.instances.keys():
        raise ValueError("Changed Creation group IDs")
    for uid, a in source.instances.items():
        b = target.instances[uid]
        if ((a.collision, a.shadow) != (b.collision, b.shadow)
                or not np.allclose(a.transform, b.transform, rtol=0, atol=atol)
                or not np.allclose(a.mesh_transform, b.mesh_transform, rtol=0, atol=atol)):
            raise ValueError(f"Changed transform, pivot or flags on {uid}")
        left, right = a.world_mesh(), b.world_mesh()
        if (not np.allclose(left.bounds, right.bounds, rtol=0, atol=atol)
                or not _same_triangles(left.triangles, right.triangles, atol)):
            raise ValueError(f"Changed geometry on {uid}")
