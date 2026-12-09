"""AST mutation operators used to validate graders.

Idea (mutation testing applied to *graders*): take a known-correct solution, inject one small
fault at a time, and check that the grader rejects it. A mutant the grader still accepts is
either (a) semantically equivalent to the original (harmless) or (b) a real grader gap.
Survivors are listed so they can be triaged, not hidden.

Operators: constant shift, bool flip, comparison flip, arithmetic swap, and/or swap,
call-strip (drop a method call such as ``.shift(1)`` / ``.normalize()`` and keep its receiver),
statement deletion (replace a statement by ``pass``).
"""

from __future__ import annotations

import ast
import copy
import random
from dataclasses import dataclass

_CMP = {
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
}
_ARITH = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}


@dataclass(frozen=True)
class Site:
    operator: str
    index: int  # index among nodes of ast.walk order
    lineno: int
    description: str


def _is_docstring(node: ast.AST, parent: ast.AST | None) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def enumerate_sites(source: str) -> list[Site]:
    tree = ast.parse(source)
    sites: list[Site] = []
    for i, node in enumerate(ast.walk(tree)):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Constant) and not isinstance(node.value, str | bytes | type(None)):
            if isinstance(node.value, bool):
                sites.append(Site("bool_flip", i, ln, f"{node.value} -> {not node.value}"))
            elif isinstance(node.value, int | float):
                sites.append(Site("const_shift", i, ln, f"constant {node.value!r}"))
        elif isinstance(node, ast.Compare) and any(type(o) in _CMP for o in node.ops):
            sites.append(Site("cmp_flip", i, ln, "comparison operator"))
        elif isinstance(node, ast.BinOp) and type(node.op) in _ARITH:
            sites.append(Site("arith_swap", i, ln, f"{type(node.op).__name__} swapped"))
        elif isinstance(node, ast.BoolOp):
            sites.append(Site("boolop_swap", i, ln, "and/or swapped"))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            sites.append(Site("call_strip", i, ln, f".{node.func.attr}(...) removed"))
        elif isinstance(
            node, ast.Assign | ast.AugAssign | ast.Expr | ast.Return
        ) and not _is_docstring(node, None):
            sites.append(Site("stmt_delete", i, ln, type(node).__name__ + " deleted"))
    return sites


def mutate(source: str, site: Site) -> str | None:
    """Return mutated source for *site*, or None if the mutation could not be applied."""
    tree = ast.parse(source)
    nodes = list(ast.walk(tree))
    target = nodes[site.index]
    parents = {id(c): p for p in nodes for c in ast.iter_child_nodes(p)}

    def replace(old: ast.AST, new: ast.AST | None) -> bool:
        parent = parents.get(id(old))
        if parent is None:
            return False
        for field, value in ast.iter_fields(parent):
            if value is old:
                setattr(parent, field, new)
                return True
            if isinstance(value, list) and old in value:
                pos = value.index(old)
                if new is None:
                    value.pop(pos)
                else:
                    value[pos] = new
                return True
        return False

    ok = False
    if site.operator == "const_shift" and isinstance(target, ast.Constant):
        v = target.value
        target.value = v + 1 if isinstance(v, int) else (v * 2 if v else 1.0)
        ok = True
    elif site.operator == "bool_flip" and isinstance(target, ast.Constant):
        target.value = not target.value
        ok = True
    elif site.operator == "cmp_flip" and isinstance(target, ast.Compare):
        target.ops = [_CMP.get(type(o), type(o))() for o in target.ops]
        ok = True
    elif site.operator == "arith_swap" and isinstance(target, ast.BinOp):
        target.op = _ARITH[type(target.op)]()
        ok = True
    elif site.operator == "boolop_swap" and isinstance(target, ast.BoolOp):
        target.op = ast.Or() if isinstance(target.op, ast.And) else ast.And()
        ok = True
    elif site.operator == "call_strip" and isinstance(target, ast.Call):
        ok = replace(target, target.func.value)  # type: ignore[union-attr]
    elif site.operator == "stmt_delete":
        ok = replace(target, ast.Pass())
    if not ok:
        return None
    ast.fix_missing_locations(tree)
    try:
        out = ast.unparse(tree)
        compile(out, "<mutant>", "exec")
        return out
    except Exception:
        return None


def sample_sites(sites: list[Site], n: int, seed: int = 0) -> list[Site]:
    """Stratified sample: spread *n* mutants across operators as evenly as possible."""
    rng = random.Random(seed)
    by_op: dict[str, list[Site]] = {}
    for s in sites:
        by_op.setdefault(s.operator, []).append(s)
    for lst in by_op.values():
        rng.shuffle(lst)
    chosen: list[Site] = []
    while len(chosen) < n and any(by_op.values()):
        for op in sorted(by_op):
            if by_op[op] and len(chosen) < n:
                chosen.append(by_op[op].pop())
    return sorted(chosen, key=lambda s: (s.lineno, s.index))


def identity(source: str) -> str:
    return ast.unparse(copy.deepcopy(ast.parse(source)))
