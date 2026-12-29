# SPDX-License-Identifier: GPL-3.0-only
"""Reads shader code: the part of GLSL and HLSL that can be drawn as a node graph. No bpy here."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

KINDS = {f"{p}{n}": k for p, k in (("vec", "float"), ("ivec", "int"), ("bvec", "bool")) for n in (2, 3, 4)}
KINDS |= {k: k for k in ("float", "int", "bool")}
SIZES = {name: int(name[-1]) if name[-1].isdigit() else 1 for name in KINDS}
MATRICES = {"mat2": 2, "mat3": 3, "mat4": 4}
TYPES = {
    **{n: n for n in MATRICES},
    **{n: "float" for n in ("float", "half", "fixed", "min16float")},
    **{"int": "int", "uint": "int", "bool": "bool"},
    **{
        f"{word}{n}": f"{kind}{n}"
        for kind, words in (
            ("vec", ("vec", "float", "half", "fixed")),
            ("ivec", ("ivec", "uvec", "int", "uint")),
            ("bvec", ("bvec", "bool")),
        )
        for word in words
        for n in (2, 3, 4)
    },
    **{n: "sampler" for n in ("sampler2D", "Texture2D")},
    "void": "void",
}
# Words only HLSL has. It works out both sides of ?: && and ||, where GLSL leaves one alone.
_HLSL = {f"{w}{n}" for w in ("float", "half", "fixed", "int", "uint", "bool") for n in (2, 3, 4)}
_HLSL |= {"half", "fixed", "min16float", "Texture2D", "SamplerState", "tex2D", "tex2Dlod"}
_HLSL |= {"lerp", "frac", "saturate", "rsqrt", "fmod", "atan2"}
_ROOM = 200_000  # letters all #defines of one file may grow into
_SKIPPED = {"highp", "mediump", "lowp", "precise", "flat", "smooth", "static", "inline", "layout"}
_TOKEN = re.compile(
    r"(?P<space>[ \t\r]+)|(?P<line>\n)|(?P<note>//[^\n]*|/\*.*?\*/)"
    r"|(?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFhHuU]?)|(?P<name>[A-Za-z_]\w*)"
    r"|(?P<op>\+\+|--|[-+*/<>=!]=|&&|\|\||[-+*/%<>=!?:;,.(){}\[\]])",
    re.S,
)
_LEVELS = {
    "||": 1,
    "&&": 2,
    "==": 3,
    "!=": 3,
    "<": 4,
    ">": 4,
    "<=": 4,
    ">=": 4,
    "+": 5,
    "-": 5,
    "*": 6,
    "/": 6,
    "%": 6,
}


class ShaderError(ValueError):
    def __init__(self, line, message):
        super().__init__(f"着色器第 {line} 行：{message}")


@dataclass
class Param:
    type: str
    name: str
    default: tuple | None = None
    way: str = "in"
    source: str = "param"  # or global, or return
    real: str = ""  # its name in the code, where a socket had to be called something else

    @property
    def size(self):
        return SIZES.get(self.type, 0)


@dataclass
class Function:
    type: str
    name: str
    params: list
    body: list
    line: int


@dataclass
class Program:
    functions: dict = field(default_factory=dict)  # the last one of each name
    overloads: dict = field(default_factory=dict)  # every one of a name, where there are several
    globals: list = field(default_factory=list)  # Param: uniform, in and out variables
    constants: list = field(default_factory=list)  # statements
    hlsl: bool = False

    def entry(self, name=""):
        if name:
            if name not in self.functions:
                raise ShaderError(1, f"没有函数 {name}，有：{'、'.join(self.functions) or '无'}")
            return self.functions[name]
        if not self.functions:
            raise ShaderError(1, "代码里没有函数")
        return self.functions.get("main") or list(self.functions.values())[-1]


def _tokens(text):
    out, line, at = [], 1, 0
    while at < len(text):
        m = _TOKEN.match(text, at)
        if m is None:
            raise ShaderError(line, f"看不懂的字符 {text[at]!r}")
        if m.lastgroup in ("num", "name", "op"):
            out.append((m.lastgroup, m[0], line))
        line += m[0].count("\n")
        at = m.end()
    return [*out, ("end", "", line)]


def _defines(text):
    """#define NAME value is filled in, the other # lines are dropped. Line numbers stay."""
    names, out, room = {}, [], _ROOM

    def fill(piece, number, busy=()):
        """A name inside its own meaning stays as it is, as in C."""

        def meant(m):
            nonlocal room
            if m[0] not in names or m[0] in busy:
                return m[0]
            room -= len(names[m[0]]) + 1
            if room < 0:
                raise ShaderError(number, "#define 展开后太长")
            if len(busy) >= 64:
                raise ShaderError(number, "#define 一层套一层，套得太深")
            return fill(names[m[0]], number, (*busy, m[0]))

        return re.sub(r"\b[A-Za-z_]\w*\b", meant, piece)

    # Comments go first: a # line inside one says nothing.
    text = re.sub(r"//[^\n]*|/\*.*?\*/", lambda m: " " + "\n" * m[0].count("\n"), text, flags=re.S)
    for number, line in enumerate(text.split("\n"), 1):
        bare = line.strip()
        if bare.startswith("#"):
            m = re.match(r"#\s*define\s+(\w+)(\(?)\s*(.*?)\s*$", bare)
            if m and m[2]:
                raise ShaderError(number, "带参数的 #define 请改写成函数")
            if m:
                names[m[1]] = m[3]
            elif re.match(r"#\s*(if|ifdef|ifndef|else|elif|endif)\b", bare):
                raise ShaderError(number, "不支持条件编译，请先留下要用的那一支")
            out.append("")
            continue
        out.append(fill(line, number))
    return "\n".join(out)


class _Parser:
    def __init__(self, text):
        self.toks, self.at = _tokens(_defines(text)), 0

    @property
    def tok(self):
        return self.toks[self.at]

    def fail(self, message):
        raise ShaderError(self.tok[2], message)

    def take(self, *wanted):
        """The next token if it is one of these, else None."""
        if self.tok[0] in ("op", "name") and self.tok[1] in wanted:
            self.at += 1
            return self.toks[self.at - 1][1]
        return None

    def need(self, text):
        if not self.take(text):
            self.fail(f"这里应该是 {text}，却是 {self.tok[1] or '结尾'}")

    def name(self):
        if self.tok[0] != "name":
            self.fail(f"这里应该是名字，却是 {self.tok[1] or '结尾'}")
        self.at += 1
        return self.toks[self.at - 1][1]

    def type(self):
        word = self.name()
        if word not in TYPES:
            self.at -= 1
            self.fail(f"不支持的类型 {word}")
        return TYPES[word]

    def is_type(self):
        return self.tok[0] == "name" and self.tok[1] in TYPES and self.toks[self.at + 1][0] == "name"

    def program(self):
        out = Program(hlsl=any(kind == "name" and text in _HLSL for kind, text, _ in self.toks))
        while self.tok[0] != "end":
            if self.take(";"):
                continue
            line, words = self.tok[2], set()
            while self.tok[1] in _SKIPPED | {
                "const",
                "uniform",
                "in",
                "out",
                "varying",
                "attribute",
                "precision",
            }:
                word = self.name()
                words.add(word)
                if word == "layout":
                    self.need("(")
                    while not self.take(")"):
                        self.at += 1
            if self.tok[1] == "struct":
                self.fail("不支持 struct，请拆成单独的变量")
            if "precision" in words:
                self.name()
                self.need(";")
                continue
            kind, name = self.type(), self.name()
            if self.take("("):
                made = self.function(kind, name, line)
                before = out.functions.pop(name, None)
                if before:
                    same = out.overloads.setdefault(name, [before])
                    if any([p.type for p in f.params] == [p.type for p in made.params] for f in same):
                        raise ShaderError(line, f"函数 {name} 写了两次，参数类型也一样")
                    same.append(made)
                out.functions[name] = made
                continue
            if words & {"uniform", "in", "out", "varying", "attribute"}:
                while True:
                    default = self.expr() if self.take("=") else None
                    out.globals.append(Param(kind, name, default, "out" if "out" in words else "in"))
                    if not self.take(","):
                        break
                    name = self.name()
                self.need(";")
            else:
                out.constants += self.declared(kind, name, line)
        return out

    def function(self, kind, name, line):
        params = []
        while not self.take(")"):
            if params:
                self.need(",")
            if self.tok[1] == "void" and self.toks[self.at + 1][1] == ")":
                self.at += 1
                continue
            way = "in"
            while self.tok[1] in _SKIPPED | {"const", "in", "out", "inout", "uniform"}:
                word = self.name()
                way = word if word in ("out", "inout") else way
            param = Param(self.type(), self.name(), way=way)
            if self.take("="):
                param.default = self.expr()
            if self.take(":"):  # HLSL semantic
                self.name()
            params.append(param)
        if self.take(":"):
            self.name()
        self.need("{")
        return Function(kind, name, params, self.block(), line)

    def block(self):
        out = []
        while not self.take("}"):
            if self.tok[0] == "end":
                self.fail("少了一个 }")
            out += self.statement()
        return out

    def body(self):
        return self.block() if self.take("{") else self.statement()

    def declared(self, kind, name, line):
        out = []
        while True:
            if self.tok[1] == "[":
                self.fail("不支持数组")
            out.append(("new", line, kind, name, self.expr() if self.take("=") else None))
            if not self.take(","):
                break
            name = self.name()
        self.need(";")
        return out

    def statement(self):
        line = self.tok[2]
        if self.take(";"):
            return []
        if self.take("{"):
            return [("block", line, self.block())]
        if self.take("return"):
            value = None if self.tok[1] == ";" else self.expr()
            self.need(";")
            return [("return", line, value)]
        if self.take("if"):
            self.need("(")
            test = self.expr()
            self.need(")")
            yes = self.body()
            return [("if", line, test, yes, self.body() if self.take("else") else [])]
        if self.take("for"):
            self.need("(")
            first = self.statement()
            test = self.expr()
            self.need(";")
            then = self.simple()
            self.need(")")
            return [("for", line, first, test, then, self.body())]
        if self.tok[1] in ("while", "do", "switch", "break", "continue", "discard"):
            self.fail(f"节点图里做不了 {self.tok[1]}")
        self.take("const")
        if self.is_type():
            return self.declared(self.type(), self.name(), line)
        out = self.simple()
        self.need(";")
        return out

    def simple(self):
        """An assignment or a bare call."""
        line, left = self.tok[2], self.expr()
        op = self.take("=", "+=", "-=", "*=", "/=", "++", "--")
        if op is None:
            if left[0] != "call":
                self.fail("这一句没有作用")
            return [("do", line, left)]
        if op in ("++", "--"):
            return [("set", line, left, ("bin", line, op[0], left, ("num", line, 1.0, "int")))]
        right = self.expr()
        return [("set", line, left, right if op == "=" else ("bin", line, op[0], left, right))]

    def expr(self):
        test = self.binary(1)
        line = self.tok[2]
        if self.take("?"):
            yes = self.expr()
            self.need(":")
            return ("pick", line, test, yes, self.expr())
        return test

    def binary(self, level):
        left = self.unary()
        while self.tok[0] == "op" and _LEVELS.get(self.tok[1], 0) >= level:
            _, op, line = self.tok
            self.at += 1
            left = ("bin", line, op, left, self.binary(_LEVELS[op] + 1))
        return left

    def unary(self):
        line = self.tok[2]
        op = self.take("-", "+", "!")
        if op:
            return ("un", line, op, self.unary())
        out = self.atom()
        while True:
            if self.take("."):
                word = self.name()
                if self.take("("):  # HLSL: map.Sample(state, uv)
                    if word != "Sample":
                        self.fail(f"不支持 .{word}()")
                    out = ("call", line, "texture", [out, self.args()[-1]])
                else:
                    out = ("part", line, out, word)
            elif self.take("["):
                out = ("at", line, out, self.expr())
                self.need("]")
            else:
                return out

    def args(self):
        out = []
        while not self.take(")"):
            if out:
                self.need(",")
            out.append(self.expr())
        return out

    def atom(self):
        kind, text, line = self.tok
        if self.take("("):
            if self.tok[1] in TYPES and self.toks[self.at + 1][1] == ")":  # HLSL cast: (float3)x
                cast = self.type()
                self.need(")")
                return ("call", line, cast, [self.unary()])
            out = self.expr()
            self.need(")")
            return out
        if kind == "num":
            self.at += 1
            whole = re.fullmatch(r"\d+[uU]?", text)
            return ("num", line, float(text.rstrip("fFhHuU")), "int" if whole else "float")
        if kind != "name":
            self.fail(f"这里不该是 {text or '结尾'}")
        self.at += 1
        if text in ("true", "false"):
            return ("num", line, float(text == "true"), "bool")
        if self.take("("):
            return ("call", line, TYPES.get(text, text), self.args())
        return ("var", line, text)


def parse(text: str, language: str = "") -> Program:
    """language: glsl or hlsl; without it, code with words only HLSL has is HLSL and the rest GLSL."""
    program = _Parser(text).program()
    if language:
        program.hlsl = language == "hlsl"
    return program
