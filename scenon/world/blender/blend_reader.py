"""Read a Studio-exported Blender asset without applying any scene or root pose."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import trimesh as tm

from ..primitives import ident


def read_asset(path: Path, uid: str, blender: Path):
    """Return the style and root-local Y-up mesh parts, with opaque base colors."""
    ident(uid)
    if not blender:
        raise ValueError("Install Blender to import .blend edits")
    path = Path(path).resolve(strict=True)
    if path.suffix.lower() != ".blend" or not path.is_file() or path.stat().st_size > 256 * 1024**2:
        raise ValueError("Expected a .blend file up to 256 MiB")
    with TemporaryDirectory() as work:
        output = Path(work)/"parts.npz"
        helper = Path(__file__).resolve().with_name("read_blend.py")
        proc = subprocess.run([blender, "--background", "--factory-startup", "--disable-autoexec",
                               path, "--python-exit-code", "1", "--python", helper, "--", uid, output],
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if proc.returncode or not output.is_file():
            log = proc.stdout.decode(errors="replace")
            message = next((s for s in log.splitlines() if s.startswith("Scenon import error:")), log[-500:])
            raise ValueError("Blender could not read this asset. " + message)
        pieces = []
        with np.load(output, allow_pickle=False) as data:
            style = data["style"].item()
            for i, (name, color) in enumerate(zip(data["names"].tolist(), data["colors"].tolist(), strict=True)):
                mesh = tm.Trimesh(data[f"v{i}"], data[f"f{i}"], process=False)
                if (not np.isfinite(mesh.vertices).all() or np.max(np.abs(mesh.vertices)) > 1e5
                        or not len(mesh.faces) or np.any(mesh.area_faces <= 0)):
                    raise ValueError(f"{name}: invalid or degenerate triangles")
                pieces.append((name, mesh, color))
        return style, pieces
