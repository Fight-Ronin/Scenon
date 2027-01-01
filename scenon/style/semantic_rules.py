"""Shared role matching and ordered stock material and pigment rules."""
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache
import re
from types import MappingProxyType
from typing import TypeVar


T = TypeVar("T")
MAX_ROLE_TOKEN_LEN = 32
_WORD = r"[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+"


@lru_cache(maxsize=512)
def tokenize_role(role: str) -> frozenset[str]:
    """Stock semantics ignore digits and match whole words."""
    return frozenset(word.lower() for word in re.findall(_WORD, role))


@lru_cache(maxsize=512)
def normalize_role_token(token: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", token.lower())


def _iter_role_spans(role: str, max_len: int):
    """Yield adjacent whole words without ever joining across an oversized word."""
    parts = [word.lower() for word in re.findall(_WORD + r"|\d+", role)]
    for i, span in enumerate(parts):
        if len(span) > max_len:
            continue
        yield span
        for j in range(i + 1, len(parts)):
            if len(span) + len(parts[j]) > max_len:
                break
            span += parts[j]
            yield span


def role_spans(role: str, *, max_len: int = MAX_ROLE_TOKEN_LEN) -> frozenset[str]:
    """Theme tokens can span adjacent words, including numeric components."""
    if max_len <= 0:
        return frozenset()
    return frozenset(_iter_role_spans(role, min(max_len, MAX_ROLE_TOKEN_LEN)))


def _matching_spans(uid, tokens):
    # Raw author UIDs can be long. Retain only configured matches.
    limit = min(MAX_ROLE_TOKEN_LEN, max(map(len, tokens), default=0))
    return tokens.intersection(_iter_role_spans(uid, limit)) if limit else set()


def sort_role_entries(mapping: Mapping[str, T]) -> tuple[tuple[str, str, T], ...]:
    entries = ((normalize_role_token(token), token, value) for token, value in mapping.items())
    return tuple(sorted(entries, key=lambda row: (-len(row[0]), -len(row[1]), row[1])))


def match_role_mapping(sorted_entries, family, uid, raw_mapping, *, skip_families=()):
    """Allow specific roles on skipped families, but suppress their generic family rule."""
    spans = _matching_spans(uid, {norm for norm, _, _ in sorted_entries})
    skip = family in skip_families
    for norm, _, value in sorted_entries:
        if norm in spans and not (skip and norm in skip_families):
            return value
    return None if skip else raw_mapping.get(family)


def _words(text):
    return frozenset(text.split())


@dataclass(frozen=True)
class MaterialRule:
    material_id: str | None
    include: frozenset[str] = frozenset()
    exclude: frozenset[str] = frozenset()
    families: tuple[str, ...] = ()
    substring: bool = False


@dataclass(frozen=True)
class EmissiveRule:
    color: str
    include: frozenset[str]
    exclude: frozenset[str] = frozenset()
    override_color: bool = False


ENDFIELD_ROLE_GROUPS = MappingProxyType({
    "curtains": _words("curtain curtains drape drapes"),
    "carpets": _words("carpet carpets rug rugs"),
    "seats": _words("sofa chair chairs armchair seat couch bench"),
    "props": _words("thread threads spool spools yarn swatch swatches book books notions jar bag fabrics "
                    "tray prop props mug vase pencil notebook"),
    "structure": _words("wall walls floor ground ceiling roof shell partition deck platform"),
    "details": _words("bookcase clock picture pictures artwork patternedrug"),
    "detail_mounts": _words("wall"),
    "detail_pairs": (_words("patterned rug"),),
    "carpet_surfaces": _words("floor"),
    "worksurface_single": _words("tablecloth worksurface"),
    "worksurface_pairs": (_words("table cloth"), _words("work surface")),
    "prop_pairs": (_words("sewing box"),),
    "warm": _words("warm"),
    "upholstery": _words("upholstery cushion"),
    "secondary": _words("secondary"),
})

# First match wins, including a deliberate scalar (None) result.
ENDFIELD_MATERIAL_RULES = (
    MaterialRule(None, families=("glass", "unlit", "emissive")),
    MaterialRule("ceramic_panel", families=("ceramic",)),
    MaterialRule("synthetic_moss", families=("foliage",)),
    MaterialRule("brushed_titanium", _words("handle fixture rail hardware pull hinge")),
    MaterialRule(None, _words("art graphic graphics poster"), families=("matte",)),
    MaterialRule("synthetic_moss", _words("plant foliage moss fern"), families=("matte",)),
    MaterialRule("ceramic_panel", _words("ceramic sanitary basin sink toilet"), families=("matte",)),
    MaterialRule("carbon_weave", ENDFIELD_ROLE_GROUPS["carpets"] | ENDFIELD_ROLE_GROUPS["curtains"]
                 | _words("cloth tablecloth tapestry")),
    MaterialRule("ribbed_deck", _words("floor ground deck platform"), _words("lamp light fan")),
    MaterialRule("brushed_titanium", families=("metal",)),
    MaterialRule("brushed_titanium", _words("lamp sconce"), families=("matte",)),
    MaterialRule("technical_polymer", families=("leather",)),
    MaterialRule("technical_polymer", _words("upholstery upholstered cushion cushions")),
    MaterialRule("technical_polymer", ENDFIELD_ROLE_GROUPS["seats"], families=("fabric",)),
    MaterialRule("cast_concrete", _words("ceiling fireplace masonry brick hearth concrete")),
    MaterialRule("modular_panel", _words("wall walls partition cabinet"), _words("clock art artwork lamp sconce")),
)

HANDPAINTED_MATERIAL_RULES = (
    MaterialRule("hearth_stone", _words("stone hearth fireplace brick"), families=("matte",), substring=True),
    MaterialRule("oak_planks", _words("floor plank oak deck beam"), families=("wood",), substring=True),
    MaterialRule("woven_rug", _words("rug carpet tapestry"), families=("fabric",), substring=True),
)


def automatic_material(rules, family, role, defaults):
    words = None
    for rule in rules:
        if rule.families and family not in rule.families:
            continue
        if rule.substring:
            text = role.lower()
            if any(token in text for token in rule.include):
                return rule.material_id
            continue
        if rule.include or rule.exclude:
            if words is None:
                words = tokenize_role(role)
            if (rule.include and words.isdisjoint(rule.include)) or not words.isdisjoint(rule.exclude):
                continue
        return rule.material_id
    return defaults.get(family)


CYAN, AMBER, DIFFUSER = "52D9E8", "FFB45B", "DCEAF0"
ENDFIELD_EMISSIVE_RULES = (
    EmissiveRule(DIFFUSER, _words("window floor wall walls ceiling"), _words("lamp fixture sconce"),
                 override_color=True),
    EmissiveRule(AMBER, _words("safety warning amber alert operation")),
    EmissiveRule(CYAN, _words("status nav navigation cyan indicator strip")),
)


def emissive_color(color, uid):
    words = tokenize_role(uid)
    for rule in ENDFIELD_EMISSIVE_RULES:
        if not rule.override_color and color.upper() in (CYAN, AMBER, DIFFUSER):
            return color.upper()
        if not words.isdisjoint(rule.include) and words.isdisjoint(rule.exclude):
            return rule.color
    return DIFFUSER


DEFAULT_PRESERVE_PIGMENT_TOKENS = (
    "artwork", "painting", "poster", "picture", "canvas", "mural", "print",
    "book", "books", "graphic", "graphics", "illustration",
)


def is_preserved_pigment(uid: str, family: str, extra_tokens: Iterable[str] = ()) -> bool:
    if extra_tokens and _matching_spans(uid, {normalize_role_token(token) for token in extra_tokens}):
        return True
    # Bookcase groups the spines with shelving. Keep its wood and hardware themed.
    if uid.lower() == "bookcase":
        return family in {"matte", "fabric", "leather"}
    words = tokenize_role(uid)
    if "lamp" in words:
        return False
    subjects = DEFAULT_PRESERVE_PIGMENT_TOKENS
    return uid.lower().endswith(subjects) or "art" in words or words == {"frame"} or not words.isdisjoint(subjects)
