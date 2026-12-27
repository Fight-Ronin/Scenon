"""Check Scenon imports without loading optional dependencies or running module code."""
import ast
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
import symtable


ROOT = Path(__file__).resolve().parents[1]
# Imports within a layer are fine. These are the permitted dependencies on other layers.
DEPENDENCIES = {
    "adapters": set(),
    "core": set(),
    "create": {"adapters", "core", "creation", "delivery", "world"},
    "style": {"core"},
    "creation": {"core", "style", "adapters"},
    "delivery": {"core"},
    "intent": {"core", "world"},
    "world": {"core", "style"},
}


def _imports(tree, package):
    """Include local imports inside functions and resolve relative names from their package."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name, None
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            for alias in node.names:
                yield node.lineno, module, alias.name


def _internal_imports():
    exports = {}
    sources = []
    for path in sorted(ROOT.rglob("*.py")):
        relative = path.relative_to(ROOT)
        if relative.parts[0] == "tests":
            continue
        package = ".".join(("scenon", *relative.parent.parts))
        module = package if path.name == "__init__.py" else f"{package}.{path.stem}"
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        sources.append((relative, package, module, tree))
        # Include re-exports and constants, but exclude names local to functions or classes.
        symbols = symtable.symtable(source, str(path), "exec").get_symbols()
        exports[module] = {s.get_name(): s for s in symbols if s.is_assigned() or s.is_imported()}

    for relative, package, origin, tree in sources:
        layer = relative.parts[0]
        for line, module, name in _imports(tree, package):
            if module.split(".")[0] != "scenon":
                continue
            location = f"{relative}:{line}"
            assert module in exports, f"{location} imports missing module {module}"
            # 'from scenon import world' and 'import scenon.world' cross the same boundary.
            target = module
            if name and name != "*":
                if f"{module}.{name}" in exports:
                    target = f"{module}.{name}"
                else:
                    # In __init__.py, 'from . import missing' creates its own import binding.
                    symbol = exports[module].get(name)
                    assert symbol and (module != origin or symbol.is_assigned()), (
                        f"{location} imports missing {name} from {module}"
                    )
            yield location, layer, origin, target


def test_internal_imports_and_layer_boundaries():
    for location, layer, _, target in _internal_imports():
        if layer in DEPENDENCIES and target != "scenon":
            dependency = target.split(".")[1]
            assert dependency == layer or dependency in DEPENDENCIES[layer], (
                f"{location} imports {target} across the {layer} boundary"
            )


def test_no_module_import_cycles():
    """Include package initializers, cross-layer dependencies and function-local imports."""
    graph = TopologicalSorter()
    for _, _, origin, target in _internal_imports():
        graph.add(origin, target)
    # CycleError reports the complete chain of module names.
    graph.prepare()
