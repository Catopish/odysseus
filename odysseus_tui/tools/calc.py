"""calculate: exact arithmetic for the model without running arbitrary code.

Expressions are parsed with `ast` and only numbers, operators and a fixed set
of math functions are evaluated, with limits so `9**9**9` can't hang the app.
"""
from __future__ import annotations

import ast
import math
import operator
import statistics

from . import Tool, ToolError, params

MAX_EXPONENT = 10_000
MAX_INT_BITS = 100_000
MAX_FACTORIAL = 5_000

_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.BitXor: operator.pow,  # models often write ^ for power
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _factorial(n):
    if not isinstance(n, int) or n < 0:
        raise ToolError("factorial needs a non-negative integer")
    if n > MAX_FACTORIAL:
        raise ToolError(f"factorial is limited to n <= {MAX_FACTORIAL}")
    return math.factorial(n)


def _list_fn(fn):
    def call(*args):
        values = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
        return fn(list(values))
    return call


FUNCTIONS = {
    **{name: getattr(math, name) for name in (
        "sqrt", "cbrt", "exp", "log2", "log10", "log1p", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "degrees", "radians", "hypot", "floor", "ceil", "trunc", "gcd", "lcm",
        "comb", "perm", "isqrt", "copysign", "fmod", "dist",
    ) if hasattr(math, name)},
    "log": math.log, "ln": math.log, "factorial": _factorial,
    "abs": abs, "round": round, "min": _list_fn(min), "max": _list_fn(max), "sum": _list_fn(sum),
    "mean": _list_fn(statistics.fmean), "median": _list_fn(statistics.median),
    "stdev": _list_fn(statistics.stdev), "pstdev": _list_fn(statistics.pstdev),
    "int": int, "float": float,
}
CONSTANTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}


def _check(value):
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > MAX_INT_BITS:
        raise ToolError("result is too large")
    return value


def _eval(node, names: dict):
    if isinstance(node, ast.Expression):
        return _eval(node.body, names)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise ToolError(f"unknown name {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_eval(node.operand, names))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _eval(node.left, names), _eval(node.right, names)
        if isinstance(node.op, (ast.Pow, ast.BitXor)) and isinstance(right, (int, float)) and abs(right) > MAX_EXPONENT:
            raise ToolError(f"exponents are limited to ±{MAX_EXPONENT}")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ToolError("division by zero")
        return _check(_BINARY[type(node.op)](left, right))
    if isinstance(node, ast.Compare) and all(type(op) in _COMPARE for op in node.ops):
        left = _eval(node.left, names)
        for op, comparator in zip(node.ops, node.comparators):
            right = _eval(comparator, names)
            if not _COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval(e, names) for e in node.elts]
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
        fn = FUNCTIONS.get(node.func.id)
        if fn is None:
            raise ToolError(f"unknown function {node.func.id!r}; available: {', '.join(sorted(FUNCTIONS))}")
        return _check(fn(*[_eval(a, names) for a in node.args]))
    raise ToolError(f"unsupported syntax: {ast.unparse(node) if hasattr(ast, 'unparse') else type(node).__name__}")


def _format(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e16:
            return str(int(value))
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(_format(v) for v in value) + "]"
    return str(value)


def calculate(expression: str) -> str:
    """Evaluate one or more `;`/newline separated statements. `name = expr`
    assigns a variable usable later in the same call; each result is shown."""
    names = dict(CONSTANTS)
    lines = []
    statements = [s.strip() for chunk in expression.split("\n") for s in chunk.split(";") if s.strip()]
    if not statements:
        raise ToolError("empty expression")
    for statement in statements:
        target = None
        head, sep, rest = statement.partition("=")
        if sep and head.strip().isidentifier() and not rest.startswith("=") and not head.endswith(("<", ">", "!")):
            target, statement = head.strip(), rest.strip()
            if target in FUNCTIONS:
                raise ToolError(f"{target!r} is a function name")
        try:
            tree = ast.parse(statement.replace("×", "*").replace("÷", "/"), mode="eval")
        except SyntaxError as e:
            raise ToolError(f"cannot parse {statement!r}: {e.msg}") from e
        try:
            value = _eval(tree, names)
        except (ArithmeticError, ValueError, TypeError) as e:
            raise ToolError(f"{statement}: {e}") from e
        if target:
            names[target] = value
        lines.append(f"{target + ' = ' if target else ''}{_format(value)}")
    return "\n".join(lines) if len(lines) > 1 else lines[0]


def calc_tools() -> list[Tool]:
    async def run(args: dict) -> str:
        return calculate(args["expression"])

    return [Tool(
        "calculate",
        "Evaluate math exactly instead of computing in your head. Supports + - * / // % ** (or ^), "
        "parentheses, comparisons, pi/e, functions like sqrt, log, ln, sin, factorial, comb, round, "
        "min/max/sum/mean/median/stdev, and variables: separate steps with ';', e.g. "
        "'price = 120; tax = price * 0.11; price + tax'.",
        params(["expression"], expression={"type": "string", "description": "Expression(s) to evaluate"}),
        run,
    )]
