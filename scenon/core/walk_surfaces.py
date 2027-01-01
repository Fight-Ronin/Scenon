"""Surface names shared by the planner and delivery collider permissions."""
import re

_WALK = set("""floor floors floorslab ground terrain terrace terraces ramp ramps stair stairs staircase step steps
               walkway pathway path hill slope meadow courtyard plaza landing deck bridge patio pavement
               sidewalk platform""".split())
_MODIFIERS = set("""upper lower north south east west main front back left right inner outer side entry top
                    bottom center mid middle high low new old base slab section part zone area surface""".split())
_PROPS = set("""cover planter ladder ottoman light chair stool table bench lamp shelf shelves cabinet desk sofa
                bed counter rail railing balustrade fence wall pillar column post tree bush boulder
                couch dresser bookcase wardrobe cushion pillow lounger pouf rug carpet mat pad
                beanbag bag futon hammock benches bushes mattress recliner fan speaker mirror basket""".split())


def _classify(uid):
    # Ignore numbers and split both UpperTerrace2 and upper_terrace_2.
    split = re.sub(r"([a-z])([A-Z])|([A-Z])(?=[A-Z][a-z])", r"\1\3_\2", str(uid))
    tokens = re.findall("[a-z]+", split.lower())
    if any(t in _PROPS or t.removesuffix("s") in _PROPS for t in tokens):
        return False, True
    head = next((t for t in reversed(tokens) if t not in _MODIFIERS), None)
    if head in _WALK:
        return True, False
    # Keep anonymous legacy slabs eligible, but never reinterpret a rejected
    # surface name (e.g. FloorDecoration) or loose rocks as a slab.
    return False, bool(set(tokens) & (_WALK | {"rock", "rocks", "stone", "stones"}))


def excluded_surface(uid):
    return _classify(uid)[1]


def walkable_uid(uid):
    return _classify(uid)[0]
