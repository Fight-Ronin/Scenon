"""Local, symlink-free roots and regular files for private scene data."""
import errno
import os
from pathlib import Path
from secrets import token_hex
import stat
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


def rename_new(source, target):
    """Publish on the same volume without replacing a concurrent writer."""
    if os.path.lexists(target):
        raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target))
    if sys.platform == "win32":
        try:
            return source.rename(target)  # Windows rename always refuses replacement.
        except FileExistsError as exc:
            raise FileExistsError(errno.EEXIST, os.strerror(errno.EEXIST), str(target)) from exc

    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    src, dst = os.fsencode(source), os.fsencode(target)
    at_args = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    if sys.platform == "darwin" and hasattr(libc, "renameatx_np"):
        libc.renameatx_np.argtypes = at_args
        libc.renameatx_np.restype = ctypes.c_int
        result = libc.renameatx_np(-2, src, -2, dst, 4)  # AT_FDCWD, RENAME_EXCL
    elif sys.platform == "darwin" and hasattr(libc, "renamex_np"):
        libc.renamex_np.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        libc.renamex_np.restype = ctypes.c_int
        result = libc.renamex_np(src, dst, 4)
    elif sys.platform == "linux" and hasattr(libc, "renameat2"):
        libc.renameat2.argtypes = at_args
        libc.renameat2.restype = ctypes.c_int
        result = libc.renameat2(-100, src, -100, dst, 1)  # AT_FDCWD, RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "Atomic exclusive rename unavailable", target)
    if result:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def atomic_write_text(path: Path, text: str):
    """Replace a local text file, respecting its mode or the creation umask."""
    target = local_file(path.parent, path.name, writing=True)
    mode = stat.S_IMODE(target.stat().st_mode) if target.exists() else None
    tmp = target.with_name(f".scenon-{token_hex(12)}.tmp")
    if mode is None:
        stream = tmp.open("x", encoding="utf-8")
    else:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp, flags, 0o600)
    try:
        if mode is not None:
            try:
                stream = os.fdopen(fd, "w", encoding="utf-8")
            except BaseException:
                os.close(fd)
                raise
        with stream:
            stream.write(text)
            if mode is not None:
                stream.flush()
                if hasattr(os, "fchmod"):
                    os.fchmod(stream.fileno(), mode)
                else:
                    tmp.chmod(mode)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)
