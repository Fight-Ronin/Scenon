"""World asset identifiers, style names and bounds shared by readers and builders."""
import re

import numpy as np

from scenon.core.styles import WORLD_STYLE_MAP

STYLES = tuple(WORLD_STYLE_MAP.values())


def ident(s):
    if not isinstance(s, str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]{0,60}', s):
        raise ValueError('Expected simple identifier')
    return s


def _bounds(parts):
    b = np.array([mesh.bounds for _, mesh, _ in parts])
    return np.array([b[:, 0].min(0), b[:, 1].max(0)])
