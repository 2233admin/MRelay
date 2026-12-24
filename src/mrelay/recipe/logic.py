# SPDX-License-Identifier: GPL-3.0-only
"""Procedural assets: a recipe is a list of steps with parameters, so one model gives any number of variants.

{"name", "kind": prop|character|scene, "params": {"h": {"min", "max", "default"} | {"choices", "default"}},
 "let": {"x": "=h * 2"}, "steps": [...]}
Any string that starts with "=" is an expression. {"repeat": "=n", "as": "i", "steps": [...]} repeats steps.
"""

from __future__ import annotations

import ast
import json
import math
import operator
import random
import re
from typing import Any

KINDS = ("prop", "character", "scene")
NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")
MAX_STEPS = 400
_BINARY = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow,
}  # fmt: skip
_COMPARE = {
    ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
    ast.Eq: operator.eq, ast.NotEq: operator.ne,
}  # fmt: skip
_CALLS = {
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "atan2": math.atan2, "sqrt": math.sqrt,
    "radians": math.radians, "abs": abs, "min": min, "max": max, "round": round, "int": int, "len": len,
}  # fmt: skip


def evaluate(text: str, names: dict[str, Any]) -> Any:
    """Arithmetic only: no attributes, no other calls."""

    def walk(node):
        match node:
            case ast.Expression():
                return walk(node.body)
            case ast.Constant(value=int() | float() | str() as value):
                return value
            case ast.Name(id=name) if name in names:
                return names[name]
            case ast.Name(id="pi"):
                return math.pi
            case ast.BinOp() if type(node.op) in _BINARY:
                left, right = walk(node.left), walk(node.right)
                if isinstance(node.op, ast.Pow) and abs(right) > 8:
                    raise ValueError("指数不能大于 8")
                return _BINARY[type(node.op)](left, right)
            case ast.UnaryOp(op=ast.USub()):
                return -walk(node.operand)
            case ast.Compare(ops=[op]) if type(op) in _COMPARE:
                return _COMPARE[type(op)](walk(node.left), walk(node.comparators[0]))
            case ast.IfExp():
                return walk(node.body if walk(node.test) else node.orelse)
            case ast.List() | ast.Tuple():
                return [walk(e) for e in node.elts]
            case ast.Subscript():
                return walk(node.value)[walk(node.slice)]
            case ast.Call(func=ast.Name(id=name), keywords=[]) if name in _CALLS:
                return _CALLS[name](*map(walk, node.args))
            case ast.Name(id=name):
                raise ValueError(f"没有参数 {name}，可用 {sorted(names)}")
        raise ValueError(f"表达式不支持这种写法：{text}")

    try:
        value = walk(ast.parse(text, mode="eval"))
    except (SyntaxError, TypeError, IndexError, ZeroDivisionError, OverflowError) as error:
        raise ValueError(f"表达式有误：{text}（{error}）") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"表达式结果不是有限数：{text}")
    return value


def fill(value: Any, names: dict[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("="):
        return evaluate(value[1:].strip(), names)
    if isinstance(value, list):
        return [fill(v, names) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    return value


def parse(text: str) -> dict[str, Any]:
    try:
        recipe = json.loads(text)
    except json.JSONDecodeError as error:
        raise ValueError(f"配方不是有效 JSON：{error}") from None
    if not isinstance(recipe, dict) or set(recipe) - {"name", "kind", "about", "params", "let", "steps"}:
        raise ValueError("配方字段只有 name、kind、about、params、let、steps")
    if not NAME.fullmatch(str(recipe.get("name", ""))):
        raise ValueError("name 用小写字母、数字和下划线")
    if recipe.get("kind") not in KINDS:
        raise ValueError(f"kind 是 {'、'.join(KINDS)} 之一")
    if not isinstance(recipe.get("steps"), list) or not recipe["steps"]:
        raise ValueError("steps 不能为空")
    for key, spec in recipe.setdefault("params", {}).items():
        if not key.isidentifier() or not isinstance(spec, dict) or "default" not in spec:
            raise ValueError(f"参数 {key} 需要 default")
        if "choices" in spec:
            if spec["default"] not in spec["choices"]:
                raise ValueError(f"参数 {key} 的 default 不在 choices 里")
        elif not spec.get("min", math.inf) <= spec["default"] <= spec.get("max", -math.inf):
            raise ValueError(f"参数 {key} 需要 min ≤ default ≤ max")
    expand(recipe, {k: s["default"] for k, s in recipe["params"].items()})
    return recipe


def expand(recipe: dict[str, Any], values: dict[str, Any]) -> list[dict[str, Any]]:
    """The recipe's steps with every expression replaced by its value."""
    names = dict(values)
    for key, text in recipe.get("let", {}).items():
        names[key] = fill(text, names)

    def unroll(steps, names):
        for step in steps:
            if not isinstance(step, dict):
                raise ValueError("每个步骤都是对象")
            if "when" in step:
                step = dict(step)
                if not fill(step.pop("when"), names):
                    continue
            if "repeat" in step:
                for i in range(int(fill(step["repeat"], names))):
                    yield from unroll(step["steps"], {**names, step.get("as", "i"): i})
            else:
                yield fill(step, names)

    out = []
    for step in unroll(recipe["steps"], names):
        out.append(step)
        if len(out) > MAX_STEPS:
            raise ValueError(f"展开后超过 {MAX_STEPS} 步")
    return out


def check(recipe: dict[str, Any], given: dict[str, Any]) -> dict[str, Any]:
    unknown = set(given) - set(recipe["params"])
    if unknown:
        raise ValueError(f"没有参数 {sorted(unknown)}，可用 {sorted(recipe['params'])}")
    for key, value in given.items():
        spec = recipe["params"][key]
        if "choices" in spec:
            if value not in spec["choices"]:
                raise ValueError(f"{key} 只能是 {spec['choices']}")
        elif isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{key} 是数字")
        elif not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{key} 在 {spec['min']} 到 {spec['max']} 之间")
    return {k: given.get(k, s["default"]) for k, s in recipe["params"].items()}


def sample(recipe: dict[str, Any], count: int, seed: int, fixed: dict[str, Any]) -> list[dict[str, Any]]:
    """`count` parameter sets, spread out: every range is cut into `count` slices, each used once."""
    check(recipe, fixed)
    rng = random.Random(seed)
    columns = {}
    for key, spec in recipe["params"].items():
        if key in fixed:
            columns[key] = [fixed[key]] * count
        elif "choices" in spec:
            bag = [spec["choices"][i % len(spec["choices"])] for i in range(count)]
            rng.shuffle(bag)
            columns[key] = bag
        else:
            low, high = spec["min"], spec["max"]
            slots = [low + (high - low) * (i + rng.random()) / count for i in range(count)]
            rng.shuffle(slots)
            whole = all(isinstance(x, int) for x in (low, high, spec["default"]))
            columns[key] = [round(x) if whole else round(x, 4) for x in slots]
    return [{k: column[i] for k, column in columns.items()} for i in range(count)]
