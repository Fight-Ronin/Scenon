"""Normalize authored lighting within the style's energy limits."""
import math

from ..core.styles import get_profile
from .looks import _finite_number, _hex6, lighting_defaults


def _sanitize_anime_lighting(spec: dict, style: str) -> dict:
    raw_light = spec.get("lighting") if isinstance(spec.get("lighting"), dict) else {}
    lights = []
    rows = raw_light.get("lights")
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict) and isinstance(row.get("at"), list) and len(row["at"]) == 3:
            lights.append(
                {
                    "at": [_finite_number(v, 0.0) for v in row["at"]],
                    "color": _hex6(row.get("color", "fff3dc")).lstrip("#"),
                    "energy": _finite_number(row.get("energy"), 1.1, lo=0.0),
                    "range": _finite_number(row.get("range"), 7.0, 0.5, 30.0),
                    "shadow": bool(row.get("shadow", False)),
                    "size": _finite_number(row.get("size"), 0.35, 0.0, 4.0),
                    "attenuation": 1.35,
                }
            )
    # Scale the whole rig together to preserve key/fill ratios.
    energies = [light["energy"] for light in lights if light["energy"] > 0]
    if energies:
        peak = max(energies)
        rel_sum = sum(e / peak for e in energies)
        target_peak = min(peak, 1.4, 3.2 / rel_sum)
        # Account for a possible last-bit overshoot while keeping a single scale.
        if target_peak < peak or sum(energies) > 3.2:
            while sum((e / peak) * target_peak for e in energies) > 3.2:
                target_peak = math.nextafter(target_peak, 0.0)
            for light in lights:
                if light["energy"] > 0:
                    light["energy"] = (light["energy"] / peak) * target_peak

    profile = get_profile(style)
    textured = profile.textured
    defaults = lighting_defaults(style)
    default_sun = defaults["sun"]
    sun = raw_light.get("sun")
    if not isinstance(sun, list) or len(sun) != 3:
        sun = default_sun
    def color(key):
        value = _hex6(raw_light.get(key, defaults[key])).lstrip("#")
        return value.upper() if profile.uppercase_lighting else value

    extras = {}
    if textured:
        for key in ("sky_top", "sky_horizon", "ground_horizon", "sky_ground", "shadow_tint", "outline_color"):
            extras[key] = color(key)
        extras["bloom_intensity"] = _finite_number(raw_light.get("bloom_intensity"), defaults["bloom_intensity"], 0., 1.)
    else:
        extras["window_glow"] = _finite_number(raw_light.get("window_glow"), .85, 0., 1.1)
        extras["background"] = _hex6(raw_light.get("background", "cde0f5")).lstrip("#")
    return {
        **extras,
        "sun": [_finite_number(v, default) for v, default in zip(sun, default_sun)],
        "sun_energy": _finite_number(raw_light.get("sun_energy"), defaults["sun_energy"], 0., 2.2 if textured else 1.15),
        "sun_color": color("sun_color"),
        "ambient": _finite_number(raw_light.get("ambient"), defaults["ambient"], .05, .38),
        "ambient_color": color("ambient_color"),
        "ink": _finite_number(raw_light.get("ink"), defaults["ink"], 0., 2.),
        "lights": lights,
    }
