"""Conservative static local-import closure; never execute imports to discover dependencies."""
from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def resolve(module):
    parts = module.split(".")
    if parts[0].startswith("horseracing_"):
        roots = [ROOT / p / "src" for p in ("training", "features", "eval", "probability", "db", "serving")]
    else:
        roots = [ROOT / "scripts", Path(__file__).parent]
    for root in roots:
        for path in (root / Path(*parts).with_suffix(".py"), root / Path(*parts) / "__init__.py"):
            if path.is_file():
                return path
    return None


def local_closure(roots):
    pending, seen = list(roots.items()), {}
    while pending:
        name, path = pending.pop()
        if name in seen:
            continue
        seen[name] = Path(path)
        package = name if Path(path).name == "__init__.py" else name.rpartition(".")[0]
        imports = set()
        for node in ast.walk(ast.parse(Path(path).read_text())):
            if isinstance(node, ast.Import):
                imports.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    prefixes = package.split(".")[:len(package.split(".")) - node.level + 1]
                    target = ".".join(prefixes + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                if target:
                    imports.add(target)
                    imports.update(target + "." + a.name for a in node.names if a.name != "*")
        for name2 in imports:
            path2 = resolve(name2)
            if path2:
                pending.append((name2, path2))
                for i in range(1, len(name2.split("."))):
                    parent = ".".join(name2.split(".")[:i])
                    parent_path = resolve(parent)
                    if parent_path:
                        pending.append((parent, parent_path))
    return sorted(set(seen.values()))
