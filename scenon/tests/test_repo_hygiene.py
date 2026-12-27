"""Repository layout, distribution coverage, imports and documentation links."""
from fnmatch import fnmatchcase
from glob import iglob
import os
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from urllib.parse import unquote, urlsplit


REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "scenon"
READMES = ("README.md", "scenon/README.md", "docs/README.md", "scenon/tests/README.md")


def _sources():
    for path in sorted(ROOT.rglob("*.py")):
        if path.is_file() and not {"tests", "__pycache__"}.intersection(path.relative_to(ROOT).parts):
            yield path


def _setuptools():
    with (REPO / "pyproject.toml").open("rb") as config:
        return tomllib.load(config)["tool"]["setuptools"]


def test_package_root():
    assert {path.name for path in ROOT.glob("*.py")} == {"__init__.py", "__main__.py", "cli.py"}


def test_world_subpackages():
    world = ROOT / "world"
    groups = {
        "blender": {"addon", "blend_asset", "blend_reader", "blend_world", "edit_blend",
                    "edit_plan", "edit_verify", "read_blend", "roundtrip"},
        "ports": {"fbx", "unreal_smoke"},
        "studio": {"designer", "feedback", "feedback_views", "review", "views"},
    }
    for group, modules in groups.items():
        assert (world / group / "__init__.py").is_file()
        for module in modules:
            assert (world / group / f"{module}.py").is_file()
            assert not (world / f"{module}.py").exists()


def test_no_room_filenames():
    assert not [
        path.relative_to(REPO)
        for path in ROOT.rglob("room_*")
        if path.is_file() and "__pycache__" not in path.parts
    ]


def test_python_packages_are_discoverable():
    find = _setuptools()["packages"]["find"]
    for folder in sorted({path.parent for path in _sources()}):
        package = ".".join(folder.relative_to(REPO).parts)
        assert (folder / "__init__.py").is_file(), f"Missing {folder}/__init__.py"
        assert any(fnmatchcase(package, pattern) for pattern in find["include"]), package
        assert not any(fnmatchcase(package, pattern) for pattern in find.get("exclude", ())), package


def test_package_data_covers_assets():
    data = _setuptools()["package-data"]
    for package, subdir in (("scenon.world.ports", ""), ("scenon.world.studio", ""),
                            ("scenon.world", "templates"), ("scenon.delivery", "templates")):
        folder = REPO.joinpath(*package.split("."))
        patterns = data.get(package, []) + data.get("*", [])
        covered = {folder / name for pattern in patterns
                   for name in iglob(pattern, root_dir=folder, recursive=True)}
        assets = {path for path in (folder / subdir).rglob("*")
                  if path.is_file() and path.suffix != ".py" and "__pycache__" not in path.parts}
        assert assets, f"No assets found in {folder / subdir}"
        assert not assets - covered, f"Missing package data for {package}: {sorted(assets - covered)}"


def test_module_size_limit():
    for path in _sources():
        lines = len(path.read_text(encoding="utf-8").splitlines())
        assert lines <= 650, f"{path.relative_to(REPO)} has {lines} lines (limit 650)"


def test_import_all_modules():
    # Pytest collection may have already imported most of the package.
    check = """
from importlib import import_module
from pathlib import Path
import sys

for filename in sys.argv[1:]:
    path = Path(filename)
    source = path.parent if path.name == "__init__.py" else path.with_suffix("")
    name = ".".join(source.parts)
    try:
        module = import_module(name)
    except BaseException as exc:
        raise RuntimeError(f"Failed to import {name} from {path}") from exc
    actual = Path(module.__file__).resolve()
    if actual != path.resolve():
        raise AssertionError(f"{name} loaded from {actual}, expected {path.resolve()}")
"""
    sources = [path.relative_to(REPO) for path in _sources()]
    result = subprocess.run(
        [sys.executable, "-B", "-c", check, *sources],
        cwd=REPO, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def _markdown(path):
    """Remove fenced examples, keeping inline code for heading text."""
    lines = []
    closing = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if closing:
            if closing.fullmatch(line):
                closing = None
        elif match := re.match(r" {0,3}(`{3,}|~{3,})", line):
            fence = match[1]
            closing = re.compile(r" {0,3}" + fence + fence[0] + r"*\s*")
            lines.append("")
        else:
            lines.append(line)
    return "\n".join(lines)


_INLINE_CODE = re.compile(r"(?<!`)(`+)(?!`).*?(?<!`)\1(?!`)", re.S)
_TARGET = r"(<[^>\n]*>|(?:[^\s()]|\([^()\n]*\))+)"
_TITLE = r"""(?:\s+(?:"[^"]*"|'[^']*'|\([^)]*\)))?"""
_INLINE_LINK = re.compile(r"\[([^\]\n]*)\]\(\s*" + _TARGET + _TITLE + r"\s*\)")
_REFERENCE = re.compile(r"\[([^\]\n]*)\]\[([^\]\n]*)\]")
_DEFINITION = re.compile(r"^ {0,3}\[([^\]\n]+)\]:\s*" + _TARGET, re.M)


def _reference_key(label):
    return " ".join(label.casefold().split())


def _heading_slugs(text):
    slugs = set()
    # Match both hash-prefixed and underlined headings.
    pattern = r"^ {0,3}#{1,6}[ \t]+(.+)|^(.+)\n {0,3}(?:=+|-+)[ \t]*$"
    for match in re.finditer(pattern, text, re.M):
        heading = match[1] or match[2]
        heading = _INLINE_LINK.sub(r"\1", heading)
        heading = _REFERENCE.sub(r"\1", heading)
        plain = "".join(c for c in heading.lower() if c.isalnum() or c.isspace() or c == "-")
        base = slug = "-".join(plain.split())
        suffix = 0
        while slug in slugs:
            suffix += 1
            slug = f"{base}-{suffix}"
        slugs.add(slug)
    return slugs


def test_local_readme_links():
    broken = []
    headings = {}
    for name in READMES:
        readme = REPO / name
        text = _markdown(readme)
        headings[readme] = _heading_slugs(text)
        text = _INLINE_CODE.sub("", text)
        definitions = _DEFINITION.findall(text)
        labels = {_reference_key(label) for label, _ in definitions}
        for caption, label in _REFERENCE.findall(text):
            if _reference_key(label or caption) not in labels:
                broken.append(f"{name} -> undefined reference [{label or caption}]")

        for _, raw in _INLINE_LINK.findall(text) + definitions:
            target = raw.strip("<>")
            link = urlsplit(target)
            if link.scheme or link.netloc:
                continue
            path = (readme.parent / unquote(link.path)).resolve() if link.path else readme
            if not path.is_relative_to(REPO) or not path.exists():
                broken.append(f"{name} -> {target}")
            elif link.fragment and path.suffix.lower() == ".md":
                if path not in headings:
                    headings[path] = _heading_slugs(_markdown(path))
                if unquote(link.fragment) not in headings[path]:
                    broken.append(f"{name} -> {target}")
    assert not broken, broken
