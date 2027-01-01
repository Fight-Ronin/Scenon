"""Small, dependency-free summaries shared by delivery reports."""
from collections import Counter
import re


HERO_ROUTES = ("cloud_concept_3d", "local_library", "procedural_uv_fallback")


def hero_routes(plan):
    counts = Counter(row["route"] for row in plan["assets"].values())
    return {**{key: counts[key] for key in HERO_ROUTES}, "replaced_uids": plan.get("replaced_uids", [])}


def atmosphere_summary(settings):
    keys = ("preset", "outdoor", "density", "wind", "flicker")
    summary = {key: settings[key] for key in keys if key in settings}
    for key in ("color", "secondary_color"):
        color = settings.get(key)
        if isinstance(color, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", color):
            summary[key] = color
    return summary


def walk_summary(routes):
    return dict(passed_routes=sum(1 for r in routes if r.get("passed", True)), total_routes=len(routes),
                total_walk_m=sum(float(r.get("metres", 0)) for r in routes),
                max_drift_mm=max((float(r.get("max_lateral_m", 0)) * 1000 for r in routes), default=0.))
