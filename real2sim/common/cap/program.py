"""Load a code-as-policy program: static checks, restricted execution, per-env parameter draws.

A program file defines `play_once(api, rng)` plus UPPERCASE tuning constants and an optional
    PARAMS = {"NAME": {"dist": "uniform", "lo": .., "hi": ..} | {"dist": "choice", "options": [..]} | None, ...}
The value in the file is the nominal; the scheduler draws one value per env (env 0 keeps the nominal) and writes it into
that env's copy of the program's globals before play_once runs, so the program reads plain module constants.

Checks (code_gen / EmbodiedSWE rules): no import, no dunder names, no exec/eval/open/getattr/compile/globals; builtins
limited to a small whitelist; every PARAMS name must be a module-level constant. The program only ever sees `api`, `rng`,
`math`, `np` and its own constants: no simulator, IK, seeds or success check.
"""
import ast
import hashlib
import math

import numpy as np

SAFE_BUILTINS = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in
                 ("range", "len", "min", "max", "abs", "float", "int", "bool", "round", "dict", "list", "tuple",
                  "enumerate", "zip", "sum", "any", "all", "sorted", "reversed", "isinstance", "str", "True", "False",
                  "None", "ValueError", "Exception")
                 if (k in __builtins__ if isinstance(__builtins__, dict) else hasattr(__builtins__, k))}
BANNED_CALLS = {"exec", "eval", "open", "getattr", "setattr", "delattr", "compile", "globals", "locals", "vars",
                "__import__", "input", "breakpoint", "exit", "quit"}


class ProgramError(ValueError):
    pass


def check_source(src):
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ProgramError("imports are not allowed; the program gets api, rng, math and np")
        if isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name.startswith("__") or name in BANNED_CALLS:
                raise ProgramError(f"forbidden name: {name}")
        if isinstance(node, (ast.Global, ast.Nonlocal)):
            raise ProgramError("global/nonlocal are not allowed")
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    funcs = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    if "play_once" not in funcs:
        raise ProgramError("the program must define play_once(api, rng)")
    return tree, names


def load_program(path):
    """-> (source, sha12, nominal constants dict, PARAMS bands)."""
    src = open(path).read()
    check_source(src)
    ns = _exec(src)
    params = ns.get("PARAMS", {}) or {}
    consts = {k: v for k, v in ns.items() if k.isupper() and k != "PARAMS" and isinstance(v, (int, float, str, tuple, list))}
    for k, spec in params.items():
        if k not in consts:
            raise ProgramError(f"PARAMS['{k}'] is not a module-level constant of the program")
        if spec is not None and spec.get("dist") not in ("uniform", "choice", "loguniform"):
            raise ProgramError(f"PARAMS['{k}']: unknown dist {spec!r}")
    return src, hashlib.sha256(src.encode()).hexdigest()[:12], consts, params


def _exec(src):
    ns = {"__builtins__": SAFE_BUILTINS, "math": math, "np": np}
    exec(compile(src, "<program>", "exec"), ns)
    return ns


def draw_params(params, consts, n, gen):
    """Per-env values: {name: list of n values}; env 0 keeps the nominal. `gen` is a torch.Generator (uniform draws)."""
    import torch
    out = {}
    for k, spec in params.items():
        nominal = consts[k]
        if spec is None:
            out[k] = [nominal] * n
            continue
        u = torch.rand(n, generator=gen, device=gen.device).cpu().numpy()
        if spec["dist"] == "uniform":
            vals = spec["lo"] + u * (spec["hi"] - spec["lo"])
        elif spec["dist"] == "loguniform":
            vals = np.exp(math.log(spec["lo"]) + u * (math.log(spec["hi"]) - math.log(spec["lo"])))
        else:
            opts = spec["options"]
            vals = [opts[min(int(x * len(opts)), len(opts) - 1)] for x in u]
        vals = list(vals)
        vals[0] = nominal
        out[k] = [float(v) if isinstance(v, (np.floating, float)) else v for v in vals]
    return out


def instantiate(src, draws, i):
    """Fresh globals for env i with its drawn constants written in; returns the play_once function."""
    ns = _exec(src)
    for k, vals in draws.items():
        ns[k] = vals[i]
    return ns["play_once"]
