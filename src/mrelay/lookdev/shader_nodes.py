# SPDX-License-Identifier: GPL-3.0-only
"""Draws shader code as nodes: every call is laid out, both sides of an if are kept and one is picked.

What is constant is worked out here and gets no node. `t` is a toon_nodes._Tree.
"""

from __future__ import annotations

import math
from dataclasses import replace

import bpy

from .shader_lang import KINDS, MATRICES, SIZES, Param, ShaderError, parse

_LOOPS = 128
_WORK, _NODES = 200_000, 10_000  # steps and nodes one shader may take


def _safe(fn, other=0.0):
    def run(*args):
        try:
            return float(fn(*args))
        except (ValueError, ZeroDivisionError, OverflowError):
            return other

    return run


def _sign(x):
    return float((x > 0) - (x < 0))


# name: (math node, the same in Python, vector math node that does three at once)
_PLAIN = {
    "add": ("ADD", lambda a, b: a + b, "ADD"),
    "sub": ("SUBTRACT", lambda a, b: a - b, "SUBTRACT"),
    "mul": ("MULTIPLY", lambda a, b: a * b, "MULTIPLY"),
    "div": ("DIVIDE", _safe(lambda a, b: a / b), "DIVIDE"),
    "min": ("MINIMUM", min, "MINIMUM"),
    "max": ("MAXIMUM", max, "MAXIMUM"),
    "abs": ("ABSOLUTE", abs, "ABSOLUTE"),
    "floor": ("FLOOR", math.floor, "FLOOR"),
    "ceil": ("CEIL", math.ceil, "CEIL"),
    "fract": ("FRACT", lambda a: a - math.floor(a), "FRACTION"),
    "sin": ("SINE", math.sin, "SINE"),
    "cos": ("COSINE", math.cos, "COSINE"),
    "tan": ("TANGENT", math.tan, "TANGENT"),
    "asin": ("ARCSINE", _safe(math.asin), None),
    "acos": ("ARCCOSINE", _safe(math.acos), None),
    "atan": ("ARCTANGENT", math.atan, None),
    "atan2": ("ARCTAN2", math.atan2, None),
    "pow": ("POWER", _safe(lambda a, b: a**b if a > 0 or b == int(b) else 0.0), None),
    "sqrt": ("SQRT", _safe(math.sqrt), None),
    "inversesqrt": ("INVERSE_SQRT", _safe(lambda a: a**-0.5), None),
    "exp": ("EXPONENT", _safe(math.exp), None),
    "sign": ("SIGN", _sign, None),
    "trunc": ("TRUNC", math.trunc, None),
    "round": ("ROUND", lambda a: math.floor(a + 0.5), None),
    "mod": ("FLOORED_MODULO", _safe(lambda a, b: a - b * math.floor(a / b)), None),
    "fmod": ("MODULO", _safe(math.fmod), None),  # keeps the sign of the first
    "less": ("LESS_THAN", lambda a, b: a < b, None),
    "more": ("GREATER_THAN", lambda a, b: a > b, None),
}
_ALIAS = {"frac": "fract", "rsqrt": "inversesqrt", "lerp": "mix"}
_BIN = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "fmod", "<": "less", ">": "more"}
_WHOLE = {"add", "sub", "mul", "min", "max", "abs", "sign", "fmod"}  # of whole numbers gives one
_SAMPLE = ("texture", "texture2D", "tex2D", "textureLod", "tex2Dlod")
_LETTERS = {c: i for letters in ("xyzw", "rgba", "stpq") for i, c in enumerate(letters)}


_WHOLE_CALLS = ("min", "max", "abs", "sign", "clamp")  # whole numbers in, whole numbers out


def _common(a, b):
    """The kind two kinds meet in."""
    return a if a == b else "float" if "float" in (a, b) else "int"


class Value:
    """One to four numbers, each a constant or a socket; `whole` is a socket that carries the first three.

    kind is what the code says they are: float, int or bool.
    """

    def __init__(self, size, parts=None, whole=None, last=None, kind="float"):
        self.size, self._parts, self.whole, self.last, self.kind = size, parts, whole, last, kind

    def fixed(self):
        return self._parts is not None and all(isinstance(p, float) for p in self._parts)


class Matrix:
    """Two to four columns, each a Value of as many numbers."""

    kind, whole, last, _parts = "float", None, None, None

    def __init__(self, columns):
        self.columns, self.size = columns, f"mat{len(columns)}"

    def fixed(self):
        return all(c.fixed() for c in self.columns)


class _Builder:
    def __init__(self, t, program):
        self.t, self.program = t, program
        self.made = {}
        self.scopes = [{}]
        self.depth = self.work = self.count = self.line = 0

    # Numbers and nodes

    def new(self, kind, inputs=(), **attrs):
        """Every node of the shader comes from here, so none escapes the limit."""
        if self.count >= _NODES:
            raise ShaderError(self.line, "要的节点太多，请减少循环次数")
        self.count += 1
        return self.t.node(kind, inputs, **attrs)

    def node(self, kind, args, out=0, **attrs):
        """One node for equal calls."""
        key = (kind, out, *sorted(attrs.items()))
        key += tuple((k, a if isinstance(a, (float, tuple)) else a.as_pointer()) for k, a in args)
        if key not in self.made:
            self.made[key] = self.new(kind, args, **attrs).outputs[out]
        return self.made[key]

    def parts(self, v):
        if v._parts is None:
            v._parts = [
                self.node("ShaderNodeSeparateXYZ", ((0, v.whole),), out=k) for k in range(min(v.size, 3))
            ]
            if v.size == 4:
                v._parts.append(v.last)
        return v._parts

    def three(self, v):
        """The first three as one input: a tuple or a vector socket. A single number stands for all three."""
        if v.size == 1:
            p = v._parts[0]
            return (p, p, p) if isinstance(p, float) else p
        if v.whole is None:
            p = [*v._parts[:3], 0.0][:3]
            if all(isinstance(x, float) for x in p):
                return tuple(p)
            v.whole = self.node("ShaderNodeCombineXYZ", tuple(enumerate(p)))
        return v.whole

    def one(self, op, *a):
        node, fn, _ = _PLAIN[op]
        if all(isinstance(x, float) for x in a):
            return float(fn(*a))
        # What changes nothing gets no node.
        if op == "mul" and 0.0 in a:
            return 0.0
        for k in range(len(a)):
            idle = (
                {"mul": 1.0, "add": 0.0}.get(op)
                if k == 0
                else {"mul": 1.0, "add": 0.0, "sub": 0.0, "div": 1.0}.get(op)
            )
            if idle is not None and isinstance(a[k], float) and a[k] == idle:
                return a[1 - k]
        return self.node("ShaderNodeMath", tuple(enumerate(a)), operation=node)

    def each(self, op, *values):
        out = self._each(op, *values)
        if op in ("less", "more"):
            out.kind = "bool"
        elif op in _WHOLE and all(v.kind != "float" for v in values):
            out.kind = "int"
        return out

    def _each(self, op, *values):
        size = max(v.size for v in values)
        node = _PLAIN[op][2]
        if size == 1 or node is None or size == 2 or all(v.fixed() for v in values):
            rows = [self.parts(v) * size if v.size == 1 else self.parts(v) for v in values]
            return Value(size, [self.one(op, *column) for column in zip(*rows, strict=False)][:size])
        a = [self.three(v) for v in values]
        single = next((k for k, v in enumerate(values) if v.size == 1), None)
        if op == "mul" and single is not None:
            whole = self.node(
                "ShaderNodeVectorMath", ((0, a[1 - single]), (3, values[single]._parts[0])), operation="SCALE"
            )
        else:
            whole = self.node("ShaderNodeVectorMath", tuple(enumerate(a)), operation=node)
        last = self.one(op, *(self.parts(v)[-1] for v in values)) if size == 4 else None
        return Value(size, whole=whole, last=last)

    def pick(self, test, yes, no):
        """yes where test is 1, no where it is 0."""
        if yes is no:
            return yes
        if isinstance(yes, Matrix) and yes.size == no.size:
            pairs = zip(yes.columns, no.columns, strict=True)
            return Matrix([self.pick(test, y, n) for y, n in pairs])
        kind = _common(yes.kind, no.kind)
        if isinstance(test, float):
            return self.turn(yes if test else no, kind)
        if yes.size != no.size:
            raise ValueError("两边的分量数不一样")
        if yes.size < 3:
            pairs = zip(self.parts(yes), self.parts(no), strict=True)
            return Value(yes.size, [self._mix(test, n, y) for y, n in pairs], kind=kind)
        whole = self.node(
            "ShaderNodeMix", ((0, test), (4, self.three(no)), (5, self.three(yes))), out=1, data_type="VECTOR"
        )
        last = self._mix(test, self.parts(no)[3], self.parts(yes)[3]) if yes.size == 4 else None
        return Value(yes.size, whole=whole, last=last, kind=kind)

    def _mix(self, k, a, b):
        if isinstance(a, float) and isinstance(b, float) and a == b:
            return a
        return self.node("ShaderNodeMix", ((0, k), (2, a), (3, b)), data_type="FLOAT")

    # Functions of the language

    def call(self, name, args, line):
        name = _ALIAS.get(name, name)
        num = lambda x: Value(1, [float(x)])  # noqa: E731
        if name in MATRICES:
            return self.matrix(MATRICES[name], args, line)
        if any(isinstance(a, Matrix) for a in args):
            if name == "transpose" and len(args) == 1:
                rows = zip(*(self.parts(c) for c in args[0].columns), strict=True)
                return Matrix([Value(len(args[0].columns), list(r)) for r in rows])
            raise ShaderError(line, f"{name} 不能用在矩阵上")
        if name in SIZES:
            size, kind = SIZES[name], KINDS[name]
            args = [self.turn(a, kind) for a in args]
            if len(args) == 1 and args[0].size >= size:
                return self.swizzle(args[0], range(size))
            flat = [p for a in args for p in self.parts(a)]
            flat = flat * size if len(flat) == 1 else flat
            if len(flat) != size:
                raise ShaderError(line, f"{name} 要 {size} 个分量，给了 {len(flat)} 个")
            return Value(size, flat, kind=kind)
        if name not in _WHOLE_CALLS:  # the others work on fractions
            args = [a if callable(a) else self.turn(a, "float") for a in args]
        if name == "atan" and len(args) == 2:
            name = "atan2"
        if name in ("less", "more", "add", "sub", "mul", "div"):
            raise ShaderError(line, f"没有函数 {name}")
        if name in _PLAIN:
            return self.each(name, *args)
        if name in _SAMPLE:
            if not callable(args[0]):
                raise ShaderError(line, "第一个参数应该是贴图")
            # Blender picks the level itself; only a bias of nothing changes nothing.
            if name.lower().endswith("lod"):
                raise ShaderError(line, f"节点图里不能指定缩小层级，请把 {name} 改成 texture，并去掉层级参数")
            if any(not v.fixed() or v._parts[0] for v in args[2:]):
                raise ShaderError(line, "节点图里不能偏移缩小层级，请去掉第三个参数")
            return args[0](self, args[1])
        if name in ("all", "any") and self.program.hlsl and len(args) == 1:
            out = self.parts(self.turn(args[0], "bool"))
            while len(out) > 1:
                out = [self.one("mul" if name == "all" else "max", *out[:2]), *out[2:]]
            return Value(1, list(out), kind="bool")
        if name == "saturate":
            return self.each("min", self.each("max", args[0], num(0)), num(1))
        if name == "clamp":
            return self.each("min", self.each("max", args[0], args[1]), args[2])
        if name == "mix":
            return self.each("add", args[0], self.each("mul", self.each("sub", args[1], args[0]), args[2]))
        if name == "step":
            return self.each("sub", num(1), self.each("less", args[1], args[0]))
        if name == "smoothstep":
            k = self.each("div", self.each("sub", args[2], args[0]), self.each("sub", args[1], args[0]))
            k = self.call("saturate", [k], line)
            return self.each(
                "mul", self.each("mul", k, k), self.each("sub", num(3), self.each("mul", num(2), k))
            )
        if name in ("exp2", "log", "log2"):
            if name == "exp2":
                return self.each("pow", num(2), args[0])
            base = math.e if name == "log" else 2.0
            out = [
                _safe(math.log)(p, base)
                if isinstance(p, float)
                else self.node("ShaderNodeMath", ((0, p), (1, base)), operation="LOGARITHM")
                for p in self.parts(args[0])
            ]
            return Value(args[0].size, out)
        if name == "dot":
            a, b = args
            if a.size == 3 and not (a.fixed() and b.fixed()):
                pair = ((0, self.three(a)), (1, self.three(b)))
                return Value(1, [self.node("ShaderNodeVectorMath", pair, out=1, operation="DOT_PRODUCT")])
            total = 0.0
            for p in self.parts(self.each("mul", a, b)):
                total = self.one("add", total, p)
            return Value(1, [total])
        if name == "length":
            return self.each("sqrt", self.call("dot", [args[0], args[0]], line))
        if name == "distance":
            return self.call("length", [self.each("sub", *args)], line)
        if name == "normalize":
            if args[0].size == 3 and not args[0].fixed():
                whole = self.node("ShaderNodeVectorMath", ((0, self.three(args[0])),), operation="NORMALIZE")
                return Value(3, whole=whole)
            return self.each("div", args[0], self.call("length", args, line))
        if name == "cross":
            (a, b, c), (x, y, z) = (self.parts(v) for v in args)
            if not all(v.fixed() for v in args):
                pair = tuple(enumerate(self.three(v) for v in args))
                return Value(3, whole=self.node("ShaderNodeVectorMath", pair, operation="CROSS_PRODUCT"))
            return Value(3, [b * z - c * y, c * x - a * z, a * y - b * x])
        if name == "reflect":
            i, n = args
            twice = self.each("mul", num(2), self.call("dot", [n, i], line))
            return self.each("sub", i, self.each("mul", n, twice))
        raise ShaderError(line, f"没有函数 {name}")

    def matrix(self, n, args, line):
        """Built from one number (down the diagonal), from columns, or number by number, column first."""
        if len(args) == 1 and isinstance(args[0], Matrix):
            if len(args[0].columns) < n:
                raise ShaderError(line, "不能把小矩阵变成大矩阵")
            return Matrix([self.swizzle(c, range(n)) for c in args[0].columns[:n]])
        flat = [p for a in args for p in self.parts(self.turn(a, "float"))]
        if len(flat) == 1:
            flat = [flat[0] if row == column else 0.0 for column in range(n) for row in range(n)]
        if len(flat) != n * n:
            raise ShaderError(line, f"mat{n} 要 {n * n} 个数，给了 {len(flat)} 个")
        return Matrix([Value(n, flat[k * n : k * n + n]) for k in range(n)])

    def matrices(self, op, a, b):
        if op == "*":
            if isinstance(a, Matrix) and isinstance(b, Matrix):
                return Matrix([self.matrices(op, a, c) for c in b.columns])
            if isinstance(a, Matrix) and b.size == len(a.columns):
                out = None
                for column, p in zip(a.columns, self.parts(b), strict=True):
                    term = self.each("mul", column, Value(1, [p]))
                    out = term if out is None else self.each("add", out, term)
                return out
            if isinstance(b, Matrix) and a.size == len(b.columns):  # a row on the left
                return Value(a.size, [self.parts(self.call("dot", [a, c], self.line))[0] for c in b.columns])
        if op not in ("+", "-", "*", "/"):
            raise ValueError(f"矩阵不能用 {op}")
        n = len((a if isinstance(a, Matrix) else b).columns)
        sides = [v.columns if isinstance(v, Matrix) else [v] * n for v in (a, b)]
        if any(v.size != 1 for v in (a, b) if not isinstance(v, Matrix)):
            raise ValueError("矩阵和向量的大小对不上")
        return Matrix([self.each(_BIN[op], x, y) for x, y in zip(*sides, strict=True)])

    def swizzle(self, v, places):
        places = list(places)
        if places == [0, 1, 2] and v.whole is not None:
            return Value(3, whole=v.whole, kind=v.kind)
        parts = self.parts(v)
        return Value(len(places), [parts[p] for p in places], kind=v.kind)

    # Statements

    def find(self, name, line):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope, scope[name]
        raise ShaderError(line, f"没有定义 {name}")

    def spend(self, line):
        """Loops inside loops add up: one budget for the whole shader."""
        self.work, self.line = self.work + 1, line
        if self.work > _WORK:
            raise ShaderError(line, "要算的步数太多，请减少循环次数")

    def eval(self, e):
        kind, line = e[0], e[1]
        self.spend(line)
        try:
            if kind == "num":
                return Value(1, [e[2]], kind=e[3])
            if kind == "var":
                value = self.find(e[2], line)[1]
                if value is None:
                    raise ShaderError(line, f"{e[2]} 还没有值")
                return value
            if kind == "un":
                a = self.eval(e[3])
                if e[2] == "-" and isinstance(a, Matrix):
                    return self.matrices("*", a, Value(1, [-1.0]))
                if e[2] == "-":
                    return self.each("mul", a, Value(1, [-1.0], kind="float" if a.kind == "float" else "int"))
                return a if e[2] == "+" else self.opposite(self.turn(a, "bool"))
            if kind == "bin":
                if e[2] in ("&&", "||"):
                    return self.logic(e[2], e[3], e[4], line)
                return self.binary(e[2], self.eval(e[3]), self.eval(e[4]))
            if kind == "pick":
                test = self.truth(self.eval(e[2]), line)
                yes, no = (lambda k=k: self.eval(e[k]) for k in (3, 4))
                if self.program.hlsl:
                    return self.pick(test, yes(), no())
                if isinstance(test, float):
                    # The side not taken never runs, but its kind still counts: (true ? 1 : 2.0) is 1.0.
                    other = self.kind_of(e[4] if test else e[3])
                    value = yes() if test else no()
                    return self.turn(value, _common(value.kind, other))
                return self.pick(test, *self.either(test, yes, no, line))
            if kind == "part":
                v = self.eval(e[2])
                places = [_LETTERS.get(c, 9) for c in e[3]]
                if callable(v) or max(places) >= v.size or len(places) > 4:
                    raise ShaderError(line, f"没有分量 .{e[3]}")
                return self.swizzle(v, places)
            if kind == "at":
                v = self.eval(e[2])
                if isinstance(v, Matrix):
                    return v.columns[self.index(e[3], len(v.columns), line)]
                return self.swizzle(v, [self.index(e[3], v.size, line)])
            if e[2] in self.program.functions:
                fn, args, given = self.program.functions[e[2]], [], []
                many = e[2] in self.program.overloads
                for k, a in enumerate(e[3]):  # one after the other: the next may use what this one changes
                    args.append(self.located(a))
                    kept = not many and k < len(fn.params) and fn.params[k].way == "out"
                    given.append(None if kept else self.asked(args[k]) if many else self.eval(args[k]))
                if many:
                    fn = self.fitting(e[2], given, line)
                    for a, p in zip(args, fn.params, strict=False):
                        if p.way != "out":
                            self.has_value(a)
                return self.run(fn, args, line, given=given)
            return self.call(e[2], [self.eval(a) for a in e[3]], line)
        except ShaderError:
            raise
        except (IndexError, TypeError, ValueError, AttributeError) as err:
            raise ShaderError(line, f"这个算式算不了：参数个数或类型不对（{err}）") from err

    def fitting(self, name, given, line):
        """The function of that name whose parameters are nearest to what it is given."""

        def far(fn):
            if not len(given) <= len(fn.params) or any(p.default is None for p in fn.params[len(given) :]):
                return None
            off = 0
            for v, p in zip(given, fn.params, strict=False):
                if callable(v) or p.type == "sampler":
                    if not (callable(v) and p.type == "sampler"):
                        return None
                    continue
                if v.size != (p.type if p.type in MATRICES else p.size):
                    return None
                off += p.type not in MATRICES and v.kind != KINDS[p.type]
            return off

        ranked = [
            (d, k, fn) for k, fn in enumerate(self.program.overloads[name]) if (d := far(fn)) is not None
        ]
        if not ranked:
            raise ShaderError(line, f"没有哪个 {name} 的参数类型对得上")
        return min(ranked)[2]

    def kind_of(self, e):
        """float, int or bool: what an expression gives, told without running it."""
        kind = e[0]
        if kind == "num":
            return e[3]
        if kind == "var":
            return getattr(self.find(e[2], e[1])[1], "kind", "float")
        if kind == "un":
            return "bool" if e[2] == "!" else self.kind_of(e[3]) if e[2] == "+" else self.number_of(e[3])
        if kind == "bin":
            return self.number_of(e[3], e[4]) if e[2] in "+-*/%" else "bool"
        if kind == "pick":
            return _common(self.kind_of(e[3]), self.kind_of(e[4]))
        if kind in ("part", "at"):
            return self.kind_of(e[2])
        if e[2] in self.program.functions:
            found = self.program.overloads.get(e[2]) or [self.program.functions[e[2]]]
            kinds = {KINDS.get(fn.type, "float") for fn in found}
            return kinds.pop() if len(kinds) == 1 else "float"
        if e[2] in KINDS:
            return KINDS[e[2]]
        return self.number_of(*e[3]) if e[2] in _WHOLE_CALLS else "float"

    def number_of(self, *sides):
        return "float" if "float" in map(self.kind_of, sides) else "int"

    def located(self, e):
        """The same place with its indices worked out: what the function changes must not move it."""
        if e[0] == "part":
            return (*e[:2], self.located(e[2]), e[3])
        if e[0] != "at":
            return e
        k = self.eval(e[3])
        if k.size != 1 or not k.fixed():
            raise ShaderError(e[1], "下标必须是范围内的整数常数")
        return (*e[:2], self.located(e[2]), ("num", e[1], k._parts[0], k.kind))

    def has_value(self, e):
        root = e
        while root[0] in ("part", "at"):
            root = root[2]
        if root[0] == "var" and self.find(root[2], root[1])[1] is None:
            raise ShaderError(root[1], f"{root[2]} 还没有值")

    def asked(self, e):
        """What an argument is, to choose a function by. One not set yet counts by its declared type."""
        root = e
        while root[0] in ("part", "at"):
            root = root[2]
        if root[0] != "var":
            return self.eval(e)
        scope, old = self.find(root[2], root[1])
        if old is None:
            scope[root[2]] = self.blank(root[2], root[1])
        try:
            return self.eval(e)
        finally:
            scope[root[2]] = old

    def blank(self, name, line):
        """Nothing yet, in the type an out parameter was declared with."""
        types = {p.name: p.type for p in self.program.globals} | self.scopes[1]["$out"]
        if name not in types:
            raise ShaderError(line, f"{name} 还没有值")
        if types[name] in MATRICES:
            return self.matrix(MATRICES[types[name]], [Value(1, [0.0])], line)
        return self.typed(Value(1, [0.0]), types[name], line)

    def index(self, e, size, line):
        k = self.eval(e)
        at = k._parts[0] if k.size == 1 and k.fixed() and k.kind == "int" else -1
        if not 0 <= at < size:
            raise ShaderError(line, "下标必须是范围内的整数常数")
        return int(at)

    def turn(self, v, kind):
        """The numbers as another kind: whole ones lose their fraction, true and false are 1 and 0."""
        if v.kind == kind:
            return v
        if kind == "int" and v.kind == "float":
            v = self.each("trunc", v)
        elif kind == "bool":
            v = self.differs(v, Value(1, [0.0]))
        return Value(v.size, v._parts, v.whole, v.last, kind)

    def truth(self, v, line):
        if v.size != 1:
            raise ShaderError(line, f"条件要一个数，得到 {v.size} 个")
        return self.parts(self.turn(v, "bool"))[0]

    def opposite(self, v):
        out = self.each("sub", Value(1, [1.0]), v)
        out.kind = "bool"
        return out

    def differs(self, a, b):
        return self.each("max", self.each("less", a, b), self.each("more", a, b))

    def logic(self, op, left, right, line):
        a = self.truth(self.eval(left), line)
        stop = float(op == "||")  # what the left has to be for the right not to matter
        later = lambda: self.truth(self.eval(right), line)  # noqa: E731
        if self.program.hlsl:
            b = later()
        elif isinstance(a, float):
            b = a if a == stop else later()
        else:
            pair = (later, lambda: None) if op == "&&" else (lambda: None, later)
            b = next(x for x in self.either(a, *pair, line) if x is not None)
        return Value(1, [self.one("max" if stop else "mul", a, b)], kind="bool")

    def binary(self, op, a, b):
        if isinstance(a, Matrix) or isinstance(b, Matrix):
            return self.matrices(op, a, b)
        if 1 not in (a.size, b.size) and a.size != b.size:
            raise ValueError(f"{a.size} 个分量和 {b.size} 个分量不能一起算")
        if op in _BIN:
            out = self.each(_BIN[op], a, b)
            return self.turn(out, "int") if op == "/" and "float" not in (a.kind, b.kind) else out
        if op in ("<=", ">="):
            return self.opposite(self.each("more" if op == "<=" else "less", a, b))
        if self.program.hlsl:  # one answer per component; GLSL gives one for all
            off = self.differs(a, b)
            off.kind = "bool"
            return self.opposite(off) if op == "==" else off
        off = 0.0
        for p in self.parts(self.differs(a, b)):
            off = self.one("max", off, p)
        off = Value(1, [off], kind="bool")
        return self.opposite(off) if op == "==" else off

    def gone(self):
        """1 where the running function, or one that called it, has returned already."""
        frame = self.scopes[1] if len(self.scopes) > 1 else {"$done": 0.0, "$gone": 0.0}
        done, before = frame["$done"], frame["$gone"]
        return done if before == 0.0 else before if done == 0.0 else self.one("max", done, before)

    def run(self, fn, args, line, ready=None, given=None):
        """Lays a function out. args are expressions, given their values if those are known already.

        ready gives values by name instead.
        """
        self.depth += 1
        if self.depth > 32:
            raise ShaderError(line, f"函数 {fn.name} 调用了自己")
        if ready is None and len(args) > len(fn.params):
            raise ShaderError(line, f"{fn.name} 的参数太多")
        inner = {}
        for k, p in enumerate(fn.params):
            if ready is not None:
                inner[p.name] = ready.get(p.name)
            elif k >= len(args) and p.default is None:
                raise ShaderError(line, f"{fn.name} 少了参数 {p.name}")
            elif p.way == "out":
                inner[p.name] = None
            elif k < len(args):
                inner[p.name] = self.eval(args[k]) if given is None else given[k]
            else:
                inner[p.name] = self.eval(p.default)
            if inner[p.name] is not None and not callable(inner[p.name]) and p.type != "sampler":
                inner[p.name] = self.typed(inner[p.name], p.type, line)
        inner |= {"$ret": None, "$done": 0.0, "$gone": self.gone(), "$type": fn.type}
        inner["$out"] = {p.name: p.type for p in fn.params if p.way == "out"}
        outer, self.scopes = self.scopes, [self.scopes[0], inner]
        self.block(fn.body)
        inner, self.scopes = self.scopes[1], outer
        self.depth -= 1
        if ready is not None:
            return inner
        for k, p in enumerate(fn.params[: len(args)]):
            if p.way != "in":
                if inner[p.name] is None:
                    raise ShaderError(line, f"{fn.name} 没有给 {p.name} 赋值")
                self.store(args[k], inner[p.name], line)
        if inner["$ret"] is None and fn.type != "void":
            raise ShaderError(fn.line, f"{fn.name} 没有返回值")
        return inner["$ret"]

    def typed(self, v, type_, line):
        if type_ in MATRICES or isinstance(v, Matrix):
            if v.size != type_:
                raise ShaderError(
                    line, f"要 {type_}，得到的是{'矩阵' if isinstance(v, Matrix) else '向量或数'}"
                )
            return v
        return self.fit(v, SIZES[type_], line, KINDS[type_])

    def fit(self, v, size, line, kind="float"):
        if isinstance(v, Matrix) and v.size == size:
            return v
        if v.size not in (1, size):
            raise ShaderError(line, f"要 {size} 个分量，得到 {v.size} 个")
        v = self.turn(v, kind)
        return v if v.size == size else Value(size, self.parts(v) * size, kind=kind)

    def store(self, place, value, line):
        if place[0] == "var":
            scope, old = self.find(place[2], line)
            if callable(old):
                raise ShaderError(line, f"{place[2]} 是贴图，不能赋值")
            # After a return only what outlives the function must stay as it was.
            gone = 0.0
            if scope is self.scopes[0]:
                gone = self.gone()
            elif scope is self.scopes[1]:
                gone = scope["$done"]
            if gone == 1.0:
                return
            if old is not None:
                value = self.fit(value, old.size, line, old.kind)
            keep = isinstance(gone, float) or old is None
            scope[place[2]] = value if keep else self.pick(gone, old, value)
            return
        if place[0] not in ("part", "at"):
            raise ShaderError(line, "等号左边必须是变量")
        if place[2][0] == "var" and self.find(place[2][2], line)[1] is None:
            # out vec3 v; v.x = ...: the rest is nothing until it is set too.
            scope, _ = self.find(place[2][2], line)
            scope[place[2][2]] = self.blank(place[2][2], line)
        old = self.eval(place[2])
        if isinstance(old, Matrix):
            if place[0] == "part":
                raise ShaderError(line, "矩阵没有分量名，用下标取一列")
            columns = list(old.columns)
            k = self.index(place[3], len(columns), line)
            columns[k] = self.fit(value, columns[k].size, line)
            self.store(place[2], Matrix(columns), line)
            return
        if place[0] == "part":
            places = [_LETTERS.get(c, 9) for c in place[3]]
        else:
            places = [self.index(place[3], old.size, line)]
        if max(places) >= old.size:
            raise ShaderError(line, "没有这个分量")
        parts = list(self.parts(old))
        for k, p in zip(places, self.parts(self.fit(value, len(places), line, old.kind)), strict=True):
            parts[k] = p
        self.store(place[2], Value(old.size, parts, kind=old.kind), line)

    def block(self, body):
        self.scopes.append({})
        for s in body:
            self.statement(s)
            if self.scopes[1].get("$done") == 1.0:
                break  # nothing after a return counts
        self.scopes.pop()

    def either(self, test, yes, no, line):
        """Runs two callables, each on its own copy of the variables, then keeps what test picks."""
        before, found, after = self.scopes, [], []
        for side in (yes, no):
            self.scopes = [dict(d) for d in before]
            found.append(side())
            after.append(self.scopes)
        self.scopes = before
        for d, y, n in zip(before, *after, strict=True):
            for name in d:
                d[name] = self.merge(test, y[name], n[name])
        return found

    def statement(self, s):
        kind, line = s[0], s[1]
        self.spend(line)
        if kind == "new":
            if s[2] not in SIZES and s[2] not in MATRICES:
                raise ShaderError(line, "这里不能放贴图")
            if s[4] is not None:
                value = self.eval(s[4])
            elif s[2] in MATRICES:
                value = self.matrix(MATRICES[s[2]], [Value(1, [0.0])], line)
            else:
                value = Value(1, [0.0])
            self.scopes[-1][s[3]] = self.typed(value, s[2], line)
        elif kind == "set":
            self.store(s[2], self.eval(s[3]), line)
        elif kind == "do":
            self.eval(s[2])
        elif kind == "block":
            self.block(s[2])
        elif kind == "return":
            scope = self.scopes[1]
            if s[2] is not None:
                if scope["$type"] == "void":
                    raise ShaderError(line, "void 函数不能返回值")
                value, old = self.typed(self.eval(s[2]), scope["$type"], line), scope["$ret"]
                scope["$ret"] = value if old is None else self.pick(scope["$done"], old, value)
            scope["$done"] = 1.0
        elif kind == "if":
            test = self.truth(self.eval(s[2]), line)
            if isinstance(test, float):
                self.block(s[3] if test else s[4])
                return
            self.either(test, lambda: self.block(s[3]), lambda: self.block(s[4]), line)
        elif kind == "for":
            self.scopes.append({})
            for part in s[2]:
                self.statement(part)
            for _ in range(_LOOPS + 1):
                test = self.truth(self.eval(s[3]), line)
                if not isinstance(test, float):
                    raise ShaderError(line, "循环次数必须是常数")
                if not test:
                    break
                self.block(s[5])
                if self.scopes[1]["$done"] == 1.0:
                    break
                for part in s[4]:
                    self.statement(part)
            else:
                raise ShaderError(line, f"循环超过 {_LOOPS} 次")
            self.scopes.pop()

    def merge(self, test, yes, no):
        if yes is no or callable(yes) or isinstance(yes, str):
            return yes
        raw = (float, bpy.types.NodeSocket)
        if isinstance(yes, raw) or isinstance(no, raw):  # $done and $gone
            return self._mix(test, no, yes)
        # Set on one side only: the other side leaves nothing worth keeping.
        if yes is None or no is None:
            return yes or no
        return self.pick(test, yes, no)


def picture(image, extension="EXTEND", interpolation="Linear"):
    """A sampler that reads one image. "Closest" reads exact texels and never a shrunk copy."""

    def read(b, uv):
        node = b.new("ShaderNodeTexImage", {"Vector": b.three(uv)}, extension=extension)
        node.image, node.interpolation = image, interpolation
        return Value(4, whole=node.outputs["Color"], last=node.outputs["Alpha"])

    return read


def ramp(closure):
    """A sampler handed in from outside the group: whatever takes a place and gives a colour."""

    def read(b, uv):
        node = b.new("NodeEvaluateClosure")
        node.input_items.new("VECTOR", "Vector")
        node.output_items.new("RGBA", "Color")
        node.output_items.new("FLOAT", "Alpha")
        b.t.put(node.inputs["Closure"], closure)
        b.t.put(node.inputs["Vector"], b.three(uv))
        return Value(4, whole=node.outputs["Color"], last=node.outputs["Alpha"])

    return read


def _value(size, given):
    if isinstance(given, Value):
        return given
    if callable(given):
        return given
    if isinstance(given, bpy.types.NodeSocket):
        return Value(1, [given]) if size == 1 else Value(size, whole=given, last=1.0 if size == 4 else None)
    parts = [float(x) for x in (given if hasattr(given, "__len__") else (given,))]
    return Value(size, (parts + [1.0] * size)[:size] if len(parts) > 1 else parts * size)


def interface(program, entry):
    """What the shader asks for and what it gives back, as lists of Param with a name of their own each."""
    if any(p.type in MATRICES for p in (*entry.params, *program.globals)) or entry.type in MATRICES:
        raise ShaderError(entry.line, "节点的输入输出不能是矩阵，请拆成向量")
    params = [replace(p, real=p.name) for p in entry.params]
    others = [replace(p, real=p.name, source="global") for p in program.globals]
    if entry.type != "void":
        others.insert(0, Param(entry.type, "Result", way="out", source="return"))
    takes, gives = ([p for p in (*others, *params) if p.way != w] for w in ("out", "in"))
    for ports in (takes, gives):
        used = {p.name for p in ports if p.source == "param"}
        for k, p in enumerate(ports):
            if p.source != "param":
                name, n = p.name, 2
                while name in used:
                    name, n = f"{p.name} {n}", n + 1
                used.add(name)
                ports[k] = replace(p, name=name)
    if not gives:
        raise ShaderError(entry.line, "着色器没有输出：给函数一个返回值，或者加 out 参数")
    return takes, gives


def constants(program, entry, takes):
    """The default of every input that has one, as a number or a tuple."""
    b = _Builder(None, program)
    for s in program.constants:
        b.statement(s)
    out = {}
    for p in takes:
        if p.default is not None and p.size:
            value = b.typed(b.eval(p.default), p.type, entry.line)
            out[p.name] = value._parts[0] if value.size == 1 else (*value._parts, 0.0)[: max(value.size, 3)]
    return out


def draw(t, code, entry="", **given):
    """Lays shader code out in the tree. given: a socket, number, tuple or sampler for every input.

    An out parameter given here starts at that; one the code never sets is an error otherwise.
    Returns a dict of the outputs: a socket or a constant; four numbers come as (colour, alpha).
    """
    program = parse(code) if isinstance(code, str) else code
    fn = program.entry(entry)
    b = _Builder(t, program)
    for p in program.globals:
        b.scopes[0][p.name] = None
    for s in program.constants:
        b.statement(s)
    takes, gives = interface(program, fn)
    ready = {}
    for p in takes:
        if p.name in given:
            value = _value(p.size, given[p.name])
        elif p.default is not None:
            value = b.eval(p.default)
        else:
            raise ShaderError(fn.line, f"没有给输入 {p.name}")
        if p.source == "global":
            b.scopes[0][p.real] = value if callable(value) else b.typed(value, p.type, fn.line)
        else:
            ready[p.real] = value
    for p in gives:
        if p.source == "param" and p.way == "out" and p.name in given:
            ready[p.real] = _value(p.size, given[p.name])
    inner = b.run(fn, [], fn.line, ready)
    out = {}
    for p in gives:
        value = (
            inner["$ret"] if p.source == "return" else (inner if p.source == "param" else b.scopes[0])[p.real]
        )
        if value is None:
            raise ShaderError(fn.line, f"输出 {p.name} 没有赋值")
        value = b.typed(value, p.type, fn.line)
        parts = b.parts(value) if value.size == 4 else value._parts
        out[p.name] = parts[0] if value.size == 1 else b.three(value)
        if value.size == 4:
            out[p.name] = (out[p.name], parts[3])
    return out


def tidy(tree):
    """Puts nodes in columns, each to the right of what feeds it."""
    column = {}

    def place(node, seen=()):
        if node not in column:
            feeds = [link.from_node for s in node.inputs for link in s.links]
            column[node] = 1 + max((place(n) for n in feeds), default=-1)
        return column[node]

    rows = {}
    for node in tree.nodes:
        x = place(node)
        rows[x] = rows.get(x, 0) + 1
        node.location = (x * 200, -rows[x] * 170)
