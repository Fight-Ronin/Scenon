"""Store evaluated, local-space Blender meshes as data in portable Studio recipes."""
import base64
import re
import zlib
from pathlib import Path

import numpy as np
import trimesh as tm

from ..primitives import STYLES

# Bound both decoding and the downstream flat-shading expansion.
MAX_FACES = 500_000
MAX_PARTS = 4096


def _encode(array, dtype):
    return base64.b64encode(zlib.compress(np.asarray(array, dtype=dtype).tobytes())).decode("ascii")


def _decode(text, dtype, budget):
    if not isinstance(text, str) or budget <= 0 or len(text) > 64_000_000:
        raise ValueError("Invalid Blender mesh buffer or budget")
    stream = zlib.decompressobj()
    stride = 3 * np.dtype(dtype).itemsize
    try:
        raw = stream.decompress(base64.b64decode(text, validate=True), budget * stride + 1)
    except (ValueError, zlib.error) as error:
        raise ValueError("Corrupt Blender mesh buffer") from error
    if not stream.eof or stream.unused_data or not raw or len(raw) % stride or len(raw) > budget * stride:
        raise ValueError("Incomplete or oversized Blender mesh")
    return np.frombuffer(raw, dtype=dtype).reshape(-1, 3)


def pack(parts):
    """Coordinates are float64 before fitting. Index order and part boundaries survive replay."""
    return [dict(name=name, color=color, vertices=_encode(m.vertices, "<f8"), faces=_encode(m.faces, "<u4"))
            for name, m, color in parts]


def unpack(rows):
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_PARTS:
        raise ValueError("Expected editable Blender parts")
    parts = []
    vertices, faces = 3 * MAX_FACES, MAX_FACES
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"name", "color", "vertices", "faces"}
                or not isinstance(row["name"], str) or not 1 <= len(row["name"]) <= 256
                or not row["name"].isprintable() or not isinstance(row["color"], str)
                or not re.fullmatch("#[0-9a-fA-F]{6}", row["color"])):
            raise ValueError("Invalid Blender part or base color")
        v = _decode(row["vertices"], "<f8", vertices)
        f = _decode(row["faces"], "<u4", faces)
        vertices -= len(v)
        faces -= len(f)
        if f.max() >= len(v) or not np.isfinite(v).all() or np.max(np.abs(v)) > 1e5:
            raise ValueError("Invalid Blender vertices or indices")
        mesh = tm.Trimesh(v.copy(), f.copy(), process=False)
        if np.any(mesh.area_faces <= 0):
            raise ValueError("Degenerate Blender triangle")
        parts.append((row["name"], mesh, row["color"]))
    return parts


def validate_edits(edits):
    if not isinstance(edits, dict) or not edits or not edits.keys() <= set(STYLES):
        raise ValueError("Expected LowPoly or Voxel edits")
    for rows in edits.values():
        unpack(rows)


def edited(uid, previous, paths, blender):
    """Stage a single style or a matched pair. Never invoke Blender on recipe replay."""
    from .blend_reader import read_asset
    if not blender:
        raise ValueError("Install Blender or add it to PATH to import a .blend file")
    if not isinstance(paths, list) or not 1 <= len(paths) <= 2:
        raise ValueError("Select one .blend per style")
    source, existing = previous, {}
    if previous and "blender" in previous:
        source, existing = previous["source"], previous["blender"]
    changes = {}
    for path in paths:
        path = Path(path).resolve(strict=True)
        if path.suffix.lower() != ".blend" or not path.is_file():
            raise ValueError("Expected an edited .blend file")
        style, parts = read_asset(path, uid, blender)
        if style not in STYLES or style in changes:
            raise ValueError("Choose only one Blender file per style")
        changes[style] = pack(parts)
    return dict(blender={**existing, **changes}, source=source), list(changes)
