"""Shared discovery of local authoring and delivery tools."""
import os
from pathlib import Path
import shutil

LOCAL_GODOT = Path(__file__).resolve().parents[2] / "outputs/tools/Godot.app/Contents/MacOS/Godot"


def blender_path() -> Path | None:
    for candidate in (os.getenv("BLENDER"), "blender", "/Applications/Blender.app/Contents/MacOS/Blender"):
        if candidate and (path := shutil.which(os.path.expanduser(candidate))):
            return Path(path)
    return None


def godot_executable(override):
    configured = os.environ.get("GODOT")
    candidates = [override] if override is not None else [configured, LOCAL_GODOT]
    for candidate in candidates:
        if candidate:
            path = Path(os.path.expanduser(candidate)).absolute()
            if path.is_file() and os.access(path, os.X_OK):
                return str(path)
    if override is not None:
        raise ValueError(f"--godot must point to an executable file: {override}")
    binary = shutil.which("godot")
    if binary:
        return binary
    raise ValueError("Godot executable not found. Pass --godot PATH, set GODOT, or add godot to PATH.")
