#!/usr/bin/env python3
"""Safely compare a transcribed numeric equality. The model never evaluates it."""

import ast
import math
import operator
import re

_FUNCS = {
    "atan": math.atan, "tan": math.tan, "sin": math.sin, "cos": math.cos,
    "sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs,
    "deg": math.degrees, "rad": math.radians,
}
_NAMES = {**_FUNCS, "pi": math.pi, "e": math.e}
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow,
    ast.UAdd: operator.pos, ast.USub: operator.neg,
}


class CalcError(ValueError):
    """The expression is not a safe numeric calculation."""


_ASSIGN_PREFIX = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\s*=\s*")
_TRIG_BARE = re.compile(r"\b(sin|cos|tan)\(\s*(-?\d+(?:\.\d+)?)\s*\)")
_EQUALITY_SPLIT = re.compile(r"(.*?)\s*=\s*([^=]+)$", re.S)


def normalize(expr):
    text = str(expr).strip().replace("^", "**").replace("×", "*").replace("−", "-")
    text = text.replace("π", "pi").replace("\\%", "%").replace("\\pi", "pi")
    text = text.replace("²", "**2").replace("³", "**3")
    text = _ASSIGN_PREFIX.sub("", text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", text)

    def _trig_degrees(match):
        name, value = match.group(1), float(match.group(2))
        if abs(value) > 2 * math.pi:
            return f"{name}(rad({match.group(2)}))"
        return match.group(0)

    return _TRIG_BARE.sub(_trig_degrees, text)


def extract_equality(text):
    """Pull a numeric equality from step text when the model left left/right empty."""
    cleaned = re.sub(r"\$+", "", str(text))
    cleaned = cleaned.replace("≈", "=").replace("\\approx", "=")
    cleaned = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", cleaned)
    cleaned = cleaned.replace("\\times", "*").replace("\\cdot", "*")
    cleaned = re.sub(r"\\[a-zA-Z]+", " ", cleaned)
    cleaned = cleaned.replace("{", " ").replace("}", " ")
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    match = _EQUALITY_SPLIT.search(cleaned)
    if not match:
        return None
    left, right = match.group(1).strip(), match.group(2).strip()
    # Prefer the trailing arithmetic clause on the left side.
    for sep in (":", "：", ",", "，"):
        if sep in left:
            left = left.rsplit(sep, 1)[-1].strip()
    left = _ASSIGN_PREFIX.sub("", left).strip()
    right = right.strip().rstrip(".")
    if not left or not right:
        return None
    try:
        compare(left, right)
    except CalcError:
        return None
    return {"left": left, "right": right}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _NAMES and node.id not in _FUNCS:
        return _NAMES[node.id]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise CalcError("Exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        func = _FUNCS.get(node.func.id)
        if func and len(node.args) == 1 and not node.keywords:
            return func(_eval(node.args[0]))
    raise CalcError("Unsupported expression")


def evaluate(expr):
    try:
        value = _eval(ast.parse(normalize(expr), mode="eval").body)
    except (SyntaxError, ZeroDivisionError, ValueError, OverflowError) as exc:
        raise CalcError(str(exc)) from exc
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise CalcError("Result is not a finite number")
    return float(value)


def tolerance(expr):
    """Half a unit in the least precise displayed value, ignoring integer coefficients."""
    specs = []
    for match in re.finditer(r"\d+(?:\.\d+)?\s*%?", str(expr)):
        token = match.group(0).strip()
        percent = token.endswith("%")
        number = token[:-1] if percent else token
        places = len(number.partition(".")[2])
        scale = 0.5 * 10 ** (-places)
        specs.append((places > 0 or percent, scale / 100 if percent else scale))
    chosen = [scale for displayed, scale in specs if displayed] or [scale for _, scale in specs]
    return max(chosen) if chosen else 1e-9


def _as_degrees(expr, value, claimed):
    node = ast.parse(normalize(expr), mode="eval").body
    inverse = isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    inverse = inverse and node.func.id in {"atan", "asin", "acos"}
    if inverse and abs(value) <= 2 * math.pi < abs(claimed):
        return math.degrees(value)
    return value


def compare(left, right):
    rv = evaluate(right)
    lv = _as_degrees(left, evaluate(left), rv)
    tol = tolerance(right)
    return {
        "left_value": lv,
        "right_value": rv,
        "tolerance": tol,
        "match": abs(lv - rv) <= tol + 1e-12,
    }
