# SPDX-License-Identifier: GPL-3.0-only
"""Draws shader code as nodes: every call is laid out, both sides of an if are kept and one is picked.

What is constant is worked out here and gets no node. `t` is a toon_nodes._Tree.
"""

from __future__ import annotations

import math

import bpy

from .shader_lang import SIZES, ShaderError, parse

_LOOPS = 128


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
    "less": ("LESS_THAN", lambda a, b: a < b, None),
    "more": ("GREATER_THAN", lambda a, b: a > b, None),
}
_ALIAS = {"frac": "fract", "fmod": "mod", "rsqrt": "inversesqrt", "lerp": "mix"}
_BIN = {"+": "add", "-": "sub", "*": "mul", "/": "div", "%": "mod", "<": "less", ">": "more"}
_LETTERS = {c: i for letters in ("xyzw", "rgba", "stpq") for i, c in enumerate(letters)}


class Value:
    """One to four numbers, each a constant or a socket; `whole` is a socket that carries the first three."""

    def __init__(self, size, parts=None, whole=None, last=None):
        self.size, self._parts, self.whole, self.last = size, parts, whole, last

    def fixed(self):
        return self._parts is not None and all(isinstance(p, float) for p in self._parts)


class _Builder:
    def __init__(self, t, program):
        self.t, self.program = t, program
        self.made = {}
        self.scopes = [{}]
        self.depth = 0

    # Numbers and nodes

    def node(self, kind, args, out=0, **attrs):
        """One node for equal calls."""
        key = (kind, out, *sorted(attrs.items()))
        key += tuple((k, a if isinstance(a, (float, tuple)) else a.as_pointer()) for k, a in args)
        if key not in self.made:
            self.made[key] = self.t.node(kind, args, **attrs).outputs[out]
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
        if isinstance(test, float):
            return yes if test else no
        if yes.size != no.size:
            raise ValueError("两边的分量数不一样")
        if yes.size < 3:
            pairs = zip(self.parts(yes), self.parts(no), strict=True)
            return Value(yes.size, [self._mix(test, n, y) for y, n in pairs])
        whole = self.node(
            "ShaderNodeMix", ((0, test), (4, self.three(no)), (5, self.three(yes))), out=1, data_type="VECTOR"
        )
        last = self._mix(test, self.parts(no)[3], self.parts(yes)[3]) if yes.size == 4 else None
        return Value(yes.size, whole=whole, last=last)

    def _mix(self, k, a, b):
        if isinstance(a, float) and isinstance(b, float) and a == b:
            return a
        return self.node("ShaderNodeMix", ((0, k), (2, a), (3, b)), data_type="FLOAT")

    # Functions of the language

    def call(self, name, args, line):
        name = _ALIAS.get(name, name)
        num = lambda x: Value(1, [float(x)])  # noqa: E731
        if name in SIZES:
            size = SIZES[name]
            if len(args) == 1 and args[0].size >= size:
                return self.swizzle(args[0], range(size))
            flat = [p for a in args for p in self.parts(a)]
            flat = flat * size if len(flat) == 1 else flat
            if len(flat) != size:
                raise ShaderError(line, f"{name} 要 {size} 个分量，给了 {len(flat)} 个")
            return Value(size, flat)
        if name == "atan" and len(args) == 2:
            name = "atan2"
        if name in ("less", "more", "add", "sub", "mul", "div"):
            raise ShaderError(line, f"没有函数 {name}")
        if name in _PLAIN:
            return self.each(name, *args)
        if name in ("texture", "texture2D", "tex2D", "textureLod", "tex2Dlod"):
            if not callable(args[0]):
                raise ShaderError(line, "第一个参数应该是贴图")
            return args[0](self, args[1])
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

    def swizzle(self, v, places):
        places = list(places)
        if places == [0, 1, 2] and v.whole is not None:
            return Value(3, whole=v.whole)
        parts = self.parts(v)
        return Value(len(places), [parts[p] for p in places])

    # Statements

    def find(self, name, line):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope, scope[name]
        raise ShaderError(line, f"没有定义 {name}")

    def eval(self, e):
        kind, line = e[0], e[1]
        try:
            if kind == "num":
                return Value(1, [e[2]])
            if kind == "var":
                value = self.find(e[2], line)[1]
                if value is None:
                    raise ShaderError(line, f"{e[2]} 还没有值")
                return value
            if kind == "un":
                a = self.eval(e[3])
                if e[2] == "-":
                    return self.each("mul", a, Value(1, [-1.0]))
                return a if e[2] == "+" else self.each("sub", Value(1, [1.0]), a)
            if kind == "bin":
                return self.binary(e[2], self.eval(e[3]), self.eval(e[4]))
            if kind == "pick":
                return self.pick(self.parts(self.eval(e[2]))[0], self.eval(e[3]), self.eval(e[4]))
            if kind == "part":
                v = self.eval(e[2])
                places = [_LETTERS.get(c, 9) for c in e[3]]
                if callable(v) or max(places) >= v.size or len(places) > 4:
                    raise ShaderError(line, f"没有分量 .{e[3]}")
                return self.swizzle(v, places)
            if kind == "at":
                v, k = self.eval(e[2]), self.eval(e[3])
                if not k.fixed() or not 0 <= k._parts[0] < v.size:
                    raise ShaderError(line, "下标必须是范围内的常数")
                return self.swizzle(v, [int(k._parts[0])])
            if e[2] in self.program.functions:
                return self.run(self.program.functions[e[2]], e[3], line)
            return self.call(e[2], [self.eval(a) for a in e[3]], line)
        except ShaderError:
            raise
        except (IndexError, TypeError, ValueError, AttributeError) as err:
            raise ShaderError(line, f"这个算式算不了：参数个数或类型不对（{err}）") from err

    def binary(self, op, a, b):
        if op in _BIN:
            if 1 not in (a.size, b.size) and a.size != b.size:
                raise ValueError(f"{a.size} 个分量和 {b.size} 个分量不能一起算")
            return self.each(_BIN[op], a, b)
        if op in ("&&", "||"):
            return self.each("mul" if op == "&&" else "max", a, b)
        if op in ("<=", ">="):
            return self.each("sub", Value(1, [1.0]), self.each("more" if op == "<=" else "less", a, b))
        off = 0.0
        for p in self.parts(self.each("abs", self.each("sub", a, b))):
            off = self.one("max", off, p)
        same = self.one("less", off, 1e-6)
        return Value(1, [same if op == "==" else self.one("sub", 1.0, same)])

    def run(self, fn, args, line, ready=None):
        """Lays a function out. args are expressions; ready gives values by name instead."""
        self.depth += 1
        if self.depth > 32:
            raise ShaderError(line, f"函数 {fn.name} 调用了自己")
        if ready is None and len(args) > len(fn.params):
            raise ShaderError(line, f"{fn.name} 的参数太多")
        inner = {}
        for k, p in enumerate(fn.params):
            if ready is not None:
                inner[p.name] = ready.get(p.name)
            elif p.way == "out":
                inner[p.name] = None
            elif k < len(args):
                inner[p.name] = self.eval(args[k])
            elif p.default is not None:
                inner[p.name] = self.eval(p.default)
            else:
                raise ShaderError(line, f"{fn.name} 少了参数 {p.name}")
            if inner[p.name] is not None and not callable(inner[p.name]) and p.type != "sampler":
                inner[p.name] = self.fit(inner[p.name], SIZES[p.type], line)
        outer, self.scopes = self.scopes, [self.scopes[0], inner | {"$ret": None, "$done": 0.0}]
        self.block(fn.body)
        inner, self.scopes = self.scopes[1], outer
        self.depth -= 1
        if ready is not None:
            return inner
        for k, p in enumerate(fn.params[: len(args)]):
            if p.way != "in":
                self.store(args[k], inner[p.name], line)
        if inner["$ret"] is None and fn.type != "void":
            raise ShaderError(fn.line, f"{fn.name} 没有返回值")
        return inner["$ret"] and self.fit(inner["$ret"], SIZES[fn.type], line)

    def fit(self, v, size, line):
        if v.size == size:
            return v
        if v.size == 1:
            return Value(size, self.parts(v) * size)
        raise ShaderError(line, f"要 {size} 个分量，得到 {v.size} 个")

    def store(self, place, value, line):
        done = (
            next(s["$done"] for s in reversed(self.scopes) if "$done" in s) if len(self.scopes) > 1 else 0.0
        )
        if place[0] == "var":
            scope, old = self.find(place[2], line)
            if old is not None:
                value = self.fit(value, old.size, line)
            keep = isinstance(done, float) or old is None
            scope[place[2]] = value if keep else self.pick(done, old, value)
            return
        if place[0] not in ("part", "at"):
            raise ShaderError(line, "等号左边必须是变量")
        old = self.eval(place[2])
        if place[0] == "part":
            places = [_LETTERS.get(c, 9) for c in place[3]]
        else:
            places = [int(self.eval(place[3])._parts[0])]
        if max(places) >= old.size:
            raise ShaderError(line, "没有这个分量")
        parts = list(self.parts(old))
        for k, p in zip(places, self.parts(self.fit(value, len(places), line)), strict=True):
            parts[k] = p
        self.store(place[2], Value(old.size, parts), line)

    def block(self, body):
        self.scopes.append({})
        for s in body:
            self.statement(s)
            if len(self.scopes) > 1 and self.scopes[1].get("$done") == 1.0:
                break  # nothing after a return counts
        self.scopes.pop()

    def statement(self, s):
        kind, line = s[0], s[1]
        if kind == "new":
            size = SIZES.get(s[2])
            if size is None:
                raise ShaderError(line, "这里不能放贴图")
            value = self.eval(s[4]) if s[4] is not None else Value(size, [0.0] * size)
            self.scopes[-1][s[3]] = self.fit(value, size, line)
        elif kind == "set":
            self.store(s[2], self.eval(s[3]), line)
        elif kind == "do":
            self.eval(s[2])
        elif kind == "block":
            self.block(s[2])
        elif kind == "return":
            scope = self.scopes[1]
            if s[2] is not None:
                value = self.eval(s[2])
                scope["$ret"] = (
                    value if scope["$ret"] is None else self.pick(scope["$done"], scope["$ret"], value)
                )
            scope["$done"] = 1.0
        elif kind == "if":
            test = self.parts(self.eval(s[2]))[0]
            if isinstance(test, float):
                self.block(s[3] if test else s[4])
                return
            before = self.scopes
            self.scopes = [dict(d) for d in before]
            self.block(s[3])
            yes, self.scopes = self.scopes, [dict(d) for d in before]
            self.block(s[4])
            no, self.scopes = self.scopes, before
            for d, y, n in zip(before, yes, no, strict=True):
                for name in d:
                    d[name] = self.merge(test, y[name], n[name], line)
        elif kind == "for":
            self.scopes.append({})
            for part in s[2]:
                self.statement(part)
            for _ in range(_LOOPS + 1):
                test = self.eval(s[3])
                if not test.fixed():
                    raise ShaderError(line, "循环次数必须是常数")
                if not test._parts[0]:
                    break
                self.block(s[5])
                for part in s[4]:
                    self.statement(part)
            else:
                raise ShaderError(line, f"循环超过 {_LOOPS} 次")
            self.scopes.pop()

    def merge(self, test, yes, no, line):
        if yes is no or callable(yes):
            return yes
        if isinstance(yes, float) or isinstance(no, float) or isinstance(yes, bpy.types.NodeSocket):  # $done
            return self._mix(test, no, yes)
        # Set on one side only: the other side leaves nothing worth keeping.
        if yes is None or no is None:
            return yes or no
        return self.pick(test, yes, no)


def picture(image, extension="EXTEND"):
    """A sampler that reads one image."""

    def read(b, uv):
        node = b.t.node("ShaderNodeTexImage", {"Vector": b.three(uv)}, extension=extension)
        node.image = image
        return Value(4, whole=node.outputs["Color"], last=node.outputs["Alpha"])

    return read


def ramp(closure):
    """A sampler handed in from outside the group: whatever takes a place and gives a colour."""

    def read(b, uv):
        node = b.t.node("NodeEvaluateClosure")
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
    """What the shader asks for and what it gives back, as lists of Param."""
    from .shader_lang import Param

    every = [*program.globals, *entry.params]
    takes = [p for p in every if p.way != "out"]
    gives = [p for p in every if p.way != "in"]
    if entry.type != "void":
        gives.insert(0, Param(entry.type, "Result", way="out"))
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
        if p.default is not None and p.type != "sampler":
            value = b.fit(b.eval(p.default), SIZES[p.type], entry.line)
            out[p.name] = value._parts[0] if value.size == 1 else (*value._parts, 0.0)[: max(value.size, 3)]
    return out


def draw(t, code, entry="", **given):
    """Lays shader code out in the tree. given: a socket, number, tuple or sampler for every input.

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
            ready[p.name] = _value(SIZES.get(p.type, 0), given[p.name])
        elif p.default is not None:
            ready[p.name] = b.fit(b.eval(p.default), SIZES[p.type], fn.line)
        else:
            raise ShaderError(fn.line, f"没有给输入 {p.name}")
    for p in program.globals:
        if p.name in ready:
            b.scopes[0][p.name] = ready.pop(p.name)
    inner = b.run(fn, [], fn.line, ready)
    out = {}
    for p in gives:
        value = inner["$ret"] if p.name == "Result" else inner.get(p.name, b.scopes[0].get(p.name))
        if value is None:
            raise ShaderError(fn.line, f"输出 {p.name} 没有赋值")
        value = b.fit(value, SIZES[p.type], fn.line)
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
