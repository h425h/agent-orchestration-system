"""Arithmetic on figures that were actually read. It refuses numbers that came from nowhere."""
import ast
import operator

from rag.verify import Evidence

_OPERATIONS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
               ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
# Unit conversions: months, weeks, quarters, days, percent and thousands.
_CONSTANTS = frozenset({0, 1, 2, 4, 7, 12, 52, 100, 365, 1_000, 1_000_000, 1_000_000_000})


def calculate(expression: str, evidence: Evidence) -> str:
    """Evaluate, record the result as C1, C2, ... and return it. Raises ValueError with a usable message."""
    tree = ast.parse(expression.replace(",", "").replace("^", "**").strip(), mode="eval")
    known = {f.value for f in evidence.known_figures()} | {c.value for c in evidence.calculations.values()} | _CONSTANTS

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if not any(abs(node.value - k) <= 1e-9 * max(1, abs(k)) for k in _scaled(known)):
                raise ValueError(f"{node.value} is not in any passage you have read, so it cannot be used")
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in evidence.calculations:
            return evidence.calculations[node.id].value
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATIONS:
            return _OPERATIONS[type(node.op)](visit(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
            left, right = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("that power is too large")
            return _OPERATIONS[type(node.op)](left, right)
        raise ValueError("use only numbers, C1-style results, + - * / ** and brackets")

    try:
        value = visit(tree)
    except ZeroDivisionError:
        raise ValueError("that divides by zero") from None
    label = evidence.add_calculation(expression, value)
    return f"{label} = {value:,.6g}" if abs(value) < 1e6 else f"{label} = {value:,.2f}"


def _scaled(known: set) -> list:
    """'$4.2m' may be typed as 4200000 or as 4.2, and 25% as 25 or 0.25. Years are never scaled."""
    out = list(known)
    for value in known:
        if not (1900 <= value <= 2100):
            out += [value / 1e3, value / 1e6, value / 1e9, value / 100]
    return out


