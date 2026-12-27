# Scenon tests

Use a checkout with Python 3.11 or newer. CI runs Python 3.12 and 3.13.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[all,dev]"
python -B -m pytest -q
```

The default suite includes both pytest functions and unittest cases in `scenon/tests`, plus utility tests in `tools`. The wheel excludes these files.

## Focused checks

- [Architecture boundaries](test_architecture_boundaries.py) check internal imports and layer dependencies using the AST and symbol tables without executing module code.
- [Repository hygiene](test_repo_hygiene.py) checks source layout, filenames, package and asset coverage, module sizes, imports and local README links.

```sh
python -B -m pytest -q scenon/tests/test_architecture_boundaries.py scenon/tests/test_repo_hygiene.py
python -B -m pytest -q scenon/tests/test_scene.py scenon/tests/test_creation*.py
python -B -m pytest -q scenon/tests/test_world*.py scenon/tests/test_intent*.py
python -B -m pytest -q scenon/tests/test_cli.py scenon/tests/test_video*.py scenon/tests/test_style*.py
```

Pass `-rs` for skip reasons. Some integration tests need Blender, Godot, local captures or cached model weights. Set `GODOT` or use the bundled executable in `outputs/tools/` or `godot` on PATH.
