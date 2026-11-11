"""Static checks of the real2sim code (no Isaac Sim, no GPU, plain python 3.10+; also runs under pytest).

    python3 real2sim/tests/test_static.py

1. every .py compiles;
2. every `from real2sim.x import y` resolves to an existing module and a name defined there;
3. every file-relative path built in code (os.path.join(HERE, ...), Path(__file__).parents[n] / ..., and variables built
   from them) points inside the repo at something that exists, unless it is an output location;
4. every "real2sim/..." path written in code (not in markdown) exists.
Run it after moving or renaming anything.
"""
import ast
import os
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
CODE = REPO / "real2sim"
SKIP_DIRS = {"lerobot-cyclo", "__pycache__"}
# outputs that scripts create on first use (relative to the repo root)
OUTPUT_PREFIXES = ("data_local/", "rollouts/", "checkpoints", "reports/")


def py_files():
    for dp, dns, fns in os.walk(CODE):
        dns[:] = [d for d in dns if d not in SKIP_DIRS]
        for f in fns:
            if f.endswith(".py"):
                yield Path(dp) / f


def defined_names(path):
    tree = ast.parse(path.read_text())
    names = set()
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                for e in ast.walk(t):
                    if isinstance(e, ast.Name):
                        names.add(e.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return names


def test_compiles():
    bad = []
    for p in py_files():
        try:
            compile(p.read_text(), str(p), "exec")
        except SyntaxError as e:
            bad.append(f"{p.relative_to(REPO)}: {e}")
    assert not bad, "\n".join(bad)


def test_real2sim_imports_resolve():
    bad = []
    for p in py_files():
        for n in ast.walk(ast.parse(p.read_text())):
            if not (isinstance(n, ast.ImportFrom) and n.level == 0 and n.module and n.module.split(".")[0] == "real2sim"):
                continue
            base = REPO / n.module.replace(".", "/")
            where = f"{p.relative_to(REPO)}:{n.lineno} {n.module}"
            if base.with_suffix(".py").is_file():
                names = defined_names(base.with_suffix(".py"))
                bad += [f"{where}: no name {a.name}" for a in n.names if a.name != "*" and a.name not in names]
            elif base.is_dir():
                init = base / "__init__.py"
                for a in n.names:
                    if not ((base / f"{a.name}.py").is_file() or (base / a.name).is_dir()
                            or (init.is_file() and a.name in defined_names(init))):
                        bad.append(f"{where}: no module or name {a.name}")
            else:
                bad.append(f"{where}: no such module")
    assert not bad, "\n".join(bad)


def _eval(node, env):
    try:
        return eval(compile(ast.Expression(node), "<expr>", "eval"), {"__builtins__": {"str": str}}, env)
    except Exception:
        return None


def test_file_relative_paths_exist():
    bad = []
    for p in py_files():
        src = p.read_text()
        tree = ast.parse(src)
        env = {"os": os, "Path": Path, "__file__": str(p)}
        for n in ast.walk(tree):                      # path variables, in source order
            if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
                v = _eval(n.value, env)
                vseg = ast.get_source_segment(src, n.value) or ""
                if isinstance(v, (str, Path)) and ("__file__" in vseg or any(re.search(rf"\b{k}\b", vseg)
                                                                             for k in env if k not in ("os", "Path"))):
                    env[n.targets[0].id] = v
        for n in ast.walk(tree):
            seg = ast.get_source_segment(src, n) or ""
            is_join = isinstance(n, ast.Call) and ast.get_source_segment(src, n.func) in ("os.path.join", "Path")
            is_div = isinstance(n, ast.BinOp) and isinstance(n.op, ast.Div)
            path_vars = [k for k in env if k not in ("os", "Path", "__file__")]
            if not (is_join or is_div) or not ("__file__" in seg or any(re.search(rf"\b{k}\b", seg) for k in path_vars)):
                continue
            v = _eval(n, env)
            if v is None:                             # unknown names (loop variables, args): check the folder part
                v = _eval(n, {**env, **{x.id: "\0" for x in ast.walk(n) if isinstance(x, ast.Name) and x.id not in env}})
                if isinstance(v, (str, Path)) and "\0" in str(v):
                    head = str(v).split("\0")[0]
                    v = (head.rstrip("/") if head.endswith("/") else os.path.dirname(head)) or None
            if not isinstance(v, (str, Path)) or any(c in str(v) for c in "*{"):
                continue
            v = Path(os.path.normpath(v))
            if not v.is_absolute():
                continue
            rel = os.path.relpath(v, REPO)
            if rel.startswith("..") and "/mount/" in str(v):
                bad.append(f"{p.relative_to(REPO)}:{n.lineno} -> outside the repo: {v}")
            elif not v.exists() and not rel.startswith(OUTPUT_PREFIXES):
                bad.append(f"{p.relative_to(REPO)}:{n.lineno} -> {rel}")
    assert not bad, "\n".join(sorted(set(bad)))


def test_real2sim_paths_in_code_exist():
    pat = re.compile(r"(?<![\w/.-])(real2sim/[\w./-]+)")
    bad = []
    for dp, dns, fns in os.walk(CODE):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and d != "experiments"]
        for f in fns:
            if not f.endswith((".py", ".sh", ".sbatch")):
                continue
            p = Path(dp) / f
            for m in pat.finditer(p.read_text(errors="replace")):
                q = m.group(1).rstrip(".,:;)")
                if any(c in q for c in "*{$<") or q.endswith(("_", "-")):
                    continue
                if not (REPO / q).exists():
                    bad.append(f"{p.relative_to(REPO)}: {q}")
    assert not bad, "\n".join(sorted(set(bad)))


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print(f"PASS {name}")
            except AssertionError as e:
                failed += 1; print(f"FAIL {name}\n{e}\n")
    sys.exit(1 if failed else 0)
