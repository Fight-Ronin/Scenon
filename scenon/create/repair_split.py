"""Attribute Stage 3 diagnostics and group repairs by shared errors and physical relations."""
import ast
from collections.abc import Collection
import re

from .seating import _components, _iter_relations, _uid, resolve_endpoint, valid_raw_uid

_NUM = r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_XYZ = rf"\[{_NUM}, {_NUM}, {_NUM}\]"
_ERROR_PATTERNS = (
    r"Floating floor-mounted object (?P<compiler>[A-Za-z][A-Za-z0-9_]*) has min_y=-?\d+\.\d{3} m "
    rf"\(> -?\d+\.\d{{2}} m\)\. Seat its base flush on y={_NUM}\.",
    r"Floating floor-mounted object (?P<compiler>[A-Za-z][A-Za-z0-9_]*) has no support beneath its base\.",
    r"Group (?P<a>.+?) has no parts",
    r"Invalid part in (?P<compiler>[A-Za-z][A-Za-z0-9_]*)(?:: [^\n]+)?",
    r"Invalid group (?P<compiler>[A-Za-z][A-Za-z0-9_]*): [^\n]+",
    r"Unsupported anime part op (?:\x27[^\x27\n]*\x27|\"[^\"\n]*\") in (?P<compiler>[A-Za-z][A-Za-z0-9_]*)",
    r"invalid, nested or repeated group (?P<a>.+?)",
    r"Missing required fixed bound object ID\(s\): (?P<list>\[.*?\])\. Emit each using its exact uid\.",
    r"(?P<a>.+?) -> (?P<b>.+?) support (?:no projected contact|gap=-?\d+(?:\.\d+)? m), stable=(?:True|False)\. "
    r"Center base under child on actual top and clear upper overhangs\.",
    rf"Locked collision (?P<a>.+?) / (?P<b>.+?) \([^)\n]+\), XYZ overlap bounds {_XYZ} m\. "
    r"Separate the objects before locking\.",
    rf"(?P<a>.+?)(?::\d+)? / (?P<b>.+?)(?::\d+)? overlap {_NUM} L, XYZ bounds {_XYZ} m\. Pull flush and seal corners\.",
    r"(?P<a>.+?) top_y=-?\d+(?:\.\d+)? m\. Use only a flat slab at y=0\. "
    r"Move raised parts into their owning groups and ground furniture bases\.",
    r"(?P<a>.+?) tabletop rectangular occupancy \d+(?:\.\d+)?% < 95%\. "
    r"Replace steps with one continuous rectangular top and cloth\. Rotate the group with yaw\.",
    r"(?P<a>.+?) must be a flat collider=true fitted carpet\. Recess Floor to -0\.01 m, "
    r"use one woven slab \[-0\.01, 0\] m inside walls and seat furniture at y=0\.",
    r"(?P<a>.+?) intersects (?P<b>.+?)\. Trim to wall faces and keep legs above the finished surface\.",
)


def _aliases(spec, binding):
    return {g["uid"]: _uid(g) for g in [*spec.get("groups", []), *binding.get("objects", [])]
            if isinstance(g, dict) and valid_raw_uid(g.get("uid"))}


def extract_failing_uids(error_text: str, spec: dict, binding: dict) -> list[str]:
    """Require attribution for every diagnostic, preserving spec then binding order."""
    raw_to_canon = _aliases(spec, binding)
    known_canon = dict.fromkeys(raw_to_canon.values())
    failing = set()
    for line in filter(None, map(str.strip, error_text.splitlines())):
        for pattern in _ERROR_PATTERNS:
            if match := re.fullmatch(pattern, line):
                break
        else:
            # Older diagnostics may contain the exact raw group label without a detail suffix.
            prefix, _, raw = line.partition("Invalid part in ")
            if not prefix and ":" not in raw and raw in raw_to_canon:
                failing.add(raw_to_canon[raw])
                continue
            return []
        if match.lastgroup == "compiler":
            uid = match["compiler"]
            if uid not in known_canon:
                return []
            if line.startswith(("Invalid group ", "Invalid part in ")):
                rest = line[match.start("compiler"):]
                if any(raw != uid and (rest == raw or rest.startswith(raw + ":")) for raw in raw_to_canon):
                    return []
            failing.add(uid)
            continue
        if match.lastgroup == "list":
            try:
                tokens = ast.literal_eval(match["list"])
            except (SyntaxError, ValueError):
                return []
            if not isinstance(tokens, list) or not tokens:
                return []
        else:
            tokens = match.groups()
        for token in tokens:
            if not isinstance(token, str):
                return []
            if token in known_canon:
                failing.add(token)
            elif token in raw_to_canon:
                failing.add(raw_to_canon[token])
            else:
                return []
    return [uid for uid in known_canon if uid in failing]


def relation_neighbors(binding, uids, raw_to_canon):
    """Restrict edges to the requested IDs, resolving aliases against the whole scene."""
    neighbors = {uid: set() for uid in uids}
    known = neighbors.keys() | raw_to_canon.values()
    for rel in _iter_relations(binding):
        if rel["kind"] not in ("support", "attach", "contact"):
            continue
        a, b = (resolve_endpoint(rel[k], raw_to_canon, known) for k in ("parent", "child"))
        if a in neighbors and b in neighbors:
            neighbors[a].add(b)
            neighbors[b].add(a)
    return neighbors


def partition_repair_components(error: str, spec: dict, binding: dict,
                                failing: Collection[str]) -> list[tuple[list[str], str]]:
    """Keep shared diagnostics together and preserve their order within each repair."""
    uids = sorted(set(failing))
    if not uids:
        return []
    neighbors = relation_neighbors(binding, uids, _aliases(spec, binding))
    diagnostics = []
    for line in error.splitlines():
        if not line.strip():
            continue
        mentioned = neighbors.keys() & extract_failing_uids(line, spec, binding)
        if not mentioned:
            return [(uids, error)]
        diagnostics.append((line, mentioned))
        for uid in mentioned:
            neighbors[uid].update(mentioned - {uid})
    return [(sorted(comp), "\n".join(line for line, ids in diagnostics if ids & comp))
            for comp in _components(neighbors)]
