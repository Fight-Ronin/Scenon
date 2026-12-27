"""Local, symlink-free roots and regular files for private scene data."""
from pathlib import Path
import sys


def local_path(path):
    """Check components before resolving, including links pointing back inside."""
    path = Path(path).absolute()
    # macOS exposes its system temporary directories through these two aliases.
    if sys.platform == "darwin" and path.parts[1:2] in (("var",), ("tmp",)):
        path = Path("/private", *path.parts[1:])
    if ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError(f"Unsafe path component in {path}")
    return path.resolve()


def local_file(root, relative, *, writing=False):
    root = local_path(root)
    relative = Path(relative)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative file under {root}")
    path = local_path(root / relative)
    if not path.is_relative_to(root) or (not path.is_file() and (not writing or path.exists())):
        raise ValueError(f"Expected regular file under {root}: {relative}")
    return path
