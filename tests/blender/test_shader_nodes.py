# SPDX-License-Identifier: GPL-3.0-only
"""Shader code drawn as nodes gives what the same code gives when worked out by hand."""

import bpy
import numpy as np
import pytest

from mrelay.core.ops import REGISTRY
from mrelay.lookdev import shader_lang, shader_nodes, toon_nodes

A, B, K = (0.3, -0.7, 0.55), (0.9, 0.2, -0.4), 0.35
CASES = {
    "arithmetic": "vec3 f(vec3 a, vec3 b, float k) { return (a * b - k) / 2.0 + a * k + vec3(k) * -b; }",
    "functions": """
        vec3 f(vec3 a, vec3 b, float k) {
            vec3 n = normalize(a), h = cross(n, b);
            float d = max(dot(n, b), 0.0) + length(a - b) + distance(a, b);
            return abs(h) + fract(a * 3.3) + smoothstep(-0.8, 0.9, a) + mod(a, 0.4) + d * reflect(b, n);
        }""",
    "curves": """
        vec3 f(vec3 a, vec3 b, float k) {
            float x = log2(k) + sqrt(k) + inversesqrt(k);
            return vec3(pow(k, 2.2) + exp(-k), x, atan(a.x, b.x) + sign(a.y));
        }""",
    "swizzle": """
        vec3 f(vec3 a, vec3 b, float k) {
            vec4 q = vec4(a.zx, b.yz);
            q.yw *= 2.0; q.x += k; a[1] = 0.25;
            return q.wzy * a.y + q.xxx + vec3(q.rg, 0.0);
        }""",
    "branches": """
        #define EDGE 0.2
        float inner(float x) { if (x > EDGE) return x * 2.0; x += 5.0; return x; }
        vec3 f(vec3 a, vec3 b, float k) {
            vec3 c = vec3(0.0);
            if (a.x > 0.2 && a.y < 0.0) { c.x = 1.0; if (k >= 0.5) c.y = 3.0; else c.y = 4.0; } else c = a;
            return c + vec3(inner(a.x), inner(a.y), k == 0.35 ? 0.5 : 0.1);
        }""",
    "loop and out": """
        const float GAIN = 0.5;
        void add(inout vec3 sum, vec3 v, out float last) { sum += v; last = sum.x; }
        vec3 f(vec3 a, vec3 b, float k) {
            vec3 sum = vec3(0.0); float amp = 1.0, last;
            for (int i = 0; i < 4; i++) { add(sum, sin(a * float(i + 1)) * amp, last); amp *= GAIN; }
            return sum + last;
        }""",
    "whole numbers and lanes": """
        float told = 0.0;
        float note(float x) { told += x; return x; }
        float leaves(float x) { if (x > 0.0) return 1.0; note(5.0); return 2.0; }
        vec3 f(vec3 a, vec3 b, float k) {
            float r = leaves(a.x) + leaves(a.y);
            bool both = a.x > 1.0 && note(10.0) > 0.0;
            float p = a.y < 0.0 ? note(0.25) : note(20.0);
            int n = int(a.x * 10.0) / 2;
            return vec3(told, r + p + float(both), float(n) + float(a.x == b.x) + float(bool(k)));
        }""",
    "hlsl": """
        float3 f(float3 a, float3 b, half k) : SV_Target {
            float3 c = lerp(a, b, saturate(k * 1.5f)); c = frac(c) + (float3)k;
            return c * step(0.1h, c);
        }""",
}


@pytest.mark.parametrize("code", CASES.values(), ids=CASES)
def test_nodes_agree_with_the_code(enabled, tmp_path, code):
    group = bpy.data.node_groups.new("shader", "ShaderNodeTree")
    t = toon_nodes._Tree(group)
    want = shader_nodes.draw(t, code, a=A, b=B, k=K)["Result"]
    assert isinstance(want, tuple) and not group.nodes  # constants alone need no node

    mat = bpy.data.materials.new("shader")
    mat.node_tree.nodes.clear()
    t = toon_nodes._Tree(mat.node_tree)
    a, b = (t.node("ShaderNodeCombineXYZ", dict(enumerate(v))).outputs[0] for v in (A, B))
    k = t.node("ShaderNodeValue")
    k.outputs[0].default_value = K
    got = shader_nodes.draw(t, code, a=a, b=b, k=k.outputs[0])["Result"]
    shifted = t.vec("ADD", got, (20.0, 20.0, 20.0))  # light cannot be negative
    glow = t.node("ShaderNodeEmission", {"Color": shifted})
    t.node("ShaderNodeOutputMaterial", {0: glow.outputs[0]})
    assert _shot(mat, tmp_path) - 20.0 == pytest.approx(np.array(want), abs=0.02)


LOOPS = "".join(f"for (int {i} = 0; {i} < 100; {i}++) " for i in "abcd")


def _number(code, **given):
    t = toon_nodes._Tree(bpy.data.node_groups.new("shader", "ShaderNodeTree"))
    return next(iter(shader_nodes.draw(t, code, **given).values()))


@pytest.mark.parametrize(
    "code, want",
    [
        ("float f() { return 1 / 2; }", 0.0),
        ("float f() { return 1 / 2.0; }", 0.5),
        ("float f() { return float(int(1.9)) + float(bool(2.0)); }", 2.0),
        ("float f() { int i = 7; i /= 2; return i; }", 3.0),
        ("float f() { return fmod(-0.5, 1.0); }", -0.5),
        ("float f() { return mod(-0.5, 1.0); }", 0.5),
        ("float f() { return 0.0000005 == 0.0 ? 1.0 : 0.0; }", 0.0),
        ("/*\n#define F(x) x\n*/\nfloat f() { return 1.0; }", 1.0),
        ("#define A A + 1.0\nfloat f() { float A = 2.0; return A; }", None),
        ("float g = 0.0; float h() { for (int i = 0; i < 3; i++) { g += 1.0; return 1.0; } return 2.0; }"
         " float main() { h(); return g; }", 1.0),
        ("float g = 0.0; bool t() { g += 1.0; return true; }"
         " float main() { bool a = false && t(); bool b = true || t(); return g; }", 0.0),
        ("float g = 0.0; float t() { g += 1.0; return g; }"
         " float main() { float a = saturate(true ? 0.5 : t()); return g; }", 1.0),
        ("void f(out float Result) { Result = 0.25; }", 0.25),
        ("int n = 0; float next() { n += 1; return 10.0; } float use(float a, float b) { return a + b; }"
         " float main() { vec2 a = vec2(1.0, 2.0); return use(next(), a[n]); }", 12.0),
        ("int n = 0; float next() { n += 1; return 10.0; } float use(float a, float b) { return a + b; }"
         " float use(vec2 a, float b) { return 0.0; }"
         " float main() { vec2 a = vec2(1.0, 2.0); return use(next(), a[n]); }", 12.0),
        ("void g(out float x) { x = 9.0; } void g(out vec2 x) { x = vec2(3.0); }"
         " void main(out float x) { g(x); }", 9.0),
        ("void g(out float x) { x = 9.0; } void g(out vec2 x) { x = vec2(3.0); }"
         " void h(out vec2 x) { g(x); } float main() { vec2 a; h(a); return a.y; }", 3.0),
        ("float f() { mat2 m = mat2(1.0); m[0] = vec2(2.0); return m[0].x + m[0].y + m[1].y; }", 5.0),
        ("float f() { mat2 m = mat2(1.0); m[1].x = 4.0; m[0][1] = 3.0; return m[1].x + m[0].y; }", 7.0),
        ("float g(float x) { return x; } float g(vec2 x) { return x.x + x.y; }"
         " float f() { return g(1.0) * 10.0 + g(vec2(2.0, 3.0)); }", 15.0),
        ("float g(int x) { return 1.0; } float g(float x) { return 2.0; }"
         " float f() { return g(3) * 10.0 + g(3.0); }", 12.0),
        ("void g(inout float x) { x += 1.0; } void g(inout vec2 x) { x += 5.0; }"
         " float f() { vec2 v = vec2(1.0); g(v); return v.y; }", 6.0),
        ("float f() { mat2 m = mat2(1.0, 2.0, 3.0, 4.0); return (m * vec2(1.0, 10.0)).x; }", 31.0),
        ("float f() { mat2 m = mat2(1.0, 2.0, 3.0, 4.0); return (vec2(1.0, 10.0) * m).x; }", 21.0),
        ("float f() { mat2 m = mat2(1.0, 2.0, 3.0, 4.0);"
         " return (m * m)[1].y + (transpose(m) * 2.0)[0].y; }", 28.0),
        ("float f() { mat3 m = mat3(2.0); return dot(m * vec3(1.0, 2.0, 3.0), vec3(1.0)); }", 12.0),
        ("void g(out vec2 v) { v.x = 3.0; } float f() { vec2 v; g(v); return v.x + v.y; }", 3.0),
        ("int at = 0; void put(out float x) { at = 1; x = 9.0; }"
         " float main() { vec2 a = vec2(1.0, 2.0); put(a[at]); return a.x; }", 9.0),
        ("int n = 0; int next() { n += 1; return 0; } void add(inout float x) { x += 1.0; }"
         " float main() { vec2 a = vec2(1.0); add(a[next()]); return float(n) * 10.0 + a.x; }", 12.0),
        ("float f() { vec3 a = vec3(1.0, 2.0, 3.0); return float(a == vec3(1.0, 0.0, 3.0)); }", 0.0),
    ],
)  # fmt: skip
def test_the_rules_of_the_language(enabled, code, want):
    if want is None:
        with pytest.raises(shader_lang.ShaderError):
            _number(code)
    else:
        assert _number(code) == pytest.approx(want)


@pytest.mark.parametrize(
    "how, want",
    [
        ("dot(float3(a == b), float3(1, 10, 100))", 101.0),
        ("dot(float3(a != b), float3(1, 10, 100))", 10.0),
        ("(all(a == b) ? 1.0 : 0.0) + (any(a == b) ? 10.0 : 0.0)", 10.0),
        ("all(a.xz == b.xz) ? 1.0 : 0.0", 1.0),
    ],
)
def test_hlsl_compares_each_component(enabled, how, want):
    code = f"float f() {{ float3 a = float3(1, 2, 3); float3 b = float3(1, 0, 3); return {how}; }}"
    t = toon_nodes._Tree(bpy.data.node_groups.new("shader", "ShaderNodeTree"))
    program = shader_lang.parse(code, "hlsl")
    assert next(iter(shader_nodes.draw(t, program).values())) == pytest.approx(want)


def test_the_language_can_be_said(enabled, tmp_path):
    code = """float bump(inout float n) { n += 1.0; return n; }
        float f() { float n = 0.0; float x = true ? 0.0 : bump(n); return n; }"""
    for language, want in (("", 0.0), ("glsl", 0.0), ("hlsl", 1.0)):
        assert _number(shader_lang.parse(code, language)) == want
    file = tmp_path / "bump.hlsl"
    file.write_text(code, encoding="utf-8")
    for given, want in (({"file": str(file)}, 1.0), ({"file": str(file), "language": "glsl"}, 0.0)):
        group = bpy.data.node_groups[_run(**given).outputs["group"]]
        end = next(n for n in group.nodes if n.type == "GROUP_OUTPUT")
        assert end.inputs[0].default_value == want


@pytest.mark.parametrize("size", (2, 3))
def test_a_light_direction_of_any_size_is_wired(enabled, size):
    bpy.ops.mesh.primitive_uv_sphere_add()
    result = _run(
        code=f"float f(vec{size} lightDir) {{ return lightDir.x; }}", objects=bpy.context.object.name
    )
    assert result.ok and result.outputs["unconnected"] == [], result.message


def test_a_global_and_a_parameter_may_share_a_name(enabled):
    code = "uniform float x; float g() { return x; } float f(float x) { return x + 10.0 * g(); }"
    takes = shader_nodes.interface(shader_lang.parse(code), shader_lang.parse(code).entry("f"))[0]
    names = {p.source: p.name for p in takes}
    assert names["param"] == "x" != names["global"]
    assert _number(code, **{"x": 0.25, names["global"]: 0.5}) == pytest.approx(5.25)
    code = "float f(out float Result) { Result = 0.25; return 0.5; }"
    t = toon_nodes._Tree(bpy.data.node_groups.new("shader", "ShaderNodeTree"))
    assert sorted(shader_nodes.draw(t, code).values()) == [0.25, 0.5]


def _shot(mat, folder):
    bpy.ops.mesh.primitive_plane_add(size=4, location=(0, 0, 50))
    bpy.context.object.data.materials.append(mat)
    scene = bpy.context.scene
    camera = bpy.data.objects.new("c", bpy.data.cameras.new("c"))
    camera.location.z = 52
    scene.collection.objects.link(camera)
    scene.camera = camera
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.render.image_settings.file_format = "OPEN_EXR"
    scene.render.image_settings.color_depth = "32"
    scene.render.filepath = str(folder / "s.exr")
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath)
    return np.array(image.pixels[:]).reshape(8, 8, -1)[4, 4, :3]


@pytest.mark.parametrize(
    "code, line, says",
    [
        ("float f(float x) {\n return y; }", 2, "没有定义 y"),
        ("float f(float x) {\n\n while (x > 0.0) x -= 1.0; }", 3, "while"),
        ("float f(float x) {\n for (int i = 0; i < x; i++) x += 1.0;\n return x; }", 2, "常数"),
        ("float f(float x) { return f(x); }", 1, "调用了自己"),
        ("float f(float x) {\n vec3 v = vec3(x, x); return v.x; }", 2, "分量"),
        ("float f(float x) {\n return x + ; }", 2, "不该是 ;"),
        ("float f(float x) { return shine(x); }", 1, "没有函数 shine"),
        ("float f(float x) {\n vec3 a = vec3(x);\n a[-1] = 9.0; return a.x; }", 3, "下标"),
        ("float f(float x) {\n return vec3(x)[1.5]; }", 2, "下标"),
        (
            "#define A "
            + "A2 " * 60
            + "\n#define A2 "
            + "A3 " * 60
            + "\n#define A3 "
            + "A4 " * 60
            + "\nfloat f(float x) { return A; }",
            4,
            "太长",
        ),
        (
            "float f(float x) { float s = 0.0;\n" + LOOPS + "s += 1.0;\n return s; }",
            2,
            "步数太多",
        ),
        ("float f(sampler2D x) {\n return textureLod(x, vec2(0.0), 4.0).r; }", 2, "层级"),
        ("float f(sampler2D x) {\n return textureLod(x, vec2(0.0), 0.0).r; }", 2, "层级"),
        ("float f(float x) {\n return vec3(x)[true]; }", 2, "下标"),
        (
            "".join(f"#define N{k} N{k + 1}\n" for k in range(400)) + "float f(float x) { return N0; }",
            401,
            "套得太深",
        ),
        ("float f(float x) {\n vec3 a = vec3(x);\n a[true] = 9.0; return a.x; }", 3, "下标"),
        ("float g(float x) { return x; }\nfloat g(float y) { return y; }", 2, "写了两次"),
        (
            "float g(float x) { return x; } float g(vec2 x) { return x.x; }\n"
            "float f(float x) { return g(vec3(x)); }",
            2,
            "对得上",
        ),
        ("float f(float x) {\n return (mat3(1.0) * vec2(x)).x; }", 2, "算不了"),
        ("float f(mat3 x) { return x[0].x; }", 1, "矩阵"),
        ("void put(out float x) { x = 9.0; }\nfloat main(float x) {\n put(); return x; }", 3, "少了参数"),
        ("float f(float x) {\n mat2 m = mat2(1.0);\n m[2] = vec2(x); return m[0].x; }", 3, "下标"),
        (
            "float g(float a) { return a; } float g(vec2 a) { return a.x; }\n"
            "void h(out float o) {\n o = g(o); }\nfloat f(float x) { h(x); return x; }",
            3,
            "还没有值",
        ),
    ],
)
def test_mistakes_name_their_line(enabled, code, line, says):
    t = toon_nodes._Tree(bpy.data.node_groups.new("shader", "ShaderNodeTree"))
    x = t.node("ShaderNodeValue").outputs[0]
    x = shader_nodes.picture(None) if "sampler2D" in code else x
    with pytest.raises(shader_lang.ShaderError, match=f"第 {line} 行.*{says}"):
        shader_nodes.draw(t, code, x=x)


@pytest.mark.parametrize(
    "code, result",
    [
        ("float f() { return (true ? 1 : 2.0) / 2; }", 0.5),
        ("float f() { return (false ? vec2(1.0).x : 1) / 2; }", 0.5),
        ("float f() { return (true ? 1 : 2) / 2; }", 0.0),
        ("float g(out float s) { s = 9.0; return 1.0; }\nfloat f() { float s = 0.0;\n"
         "float r = (true ? 1 : g(s)) / 2; return r + s; }", 0.5),
        ("float f() { return (true ? 1 : max(2, 3)) / 2 + (true ? 1 : -sin(1.0)) / 4; }", 0.25),
    ],
)  # fmt: skip
def test_a_choice_has_the_kind_of_both_sides(enabled, code, result):
    t = toon_nodes._Tree(bpy.data.node_groups.new("shader", "ShaderNodeTree"))
    out = shader_nodes.draw(t, code, entry="f")["Result"]
    assert (out.default_value if hasattr(out, "default_value") else out) == pytest.approx(result)


def test_pictures_count_as_nodes(enabled, monkeypatch):
    monkeypatch.setattr(shader_nodes, "_NODES", 50)
    tree = bpy.data.node_groups.new("shader", "ShaderNodeTree")
    code = """float f(sampler2D x) {
        for (int i = 0; i < 100; i++) texture(x, vec2(0.5));
        return 1.0; }"""
    with pytest.raises(shader_lang.ShaderError, match=r"第 2 行.*节点太多"):
        shader_nodes.draw(toon_nodes._Tree(tree), code, x=shader_nodes.picture(None))
    assert len(tree.nodes) == 50


def _run(**params):
    return REGISTRY.invoke("lookdev.shader_nodes", params, bpy.context, actor="human")


CODE = """
vec3 bright(vec3 c, float k) { return c * k; }
vec4 main(vec3 normal, vec3 lightDir, vec3 color, sampler2D tex, vec2 uv, float gain = 0.5) {
    return vec4(bright(color, gain) * max(dot(normal, lightDir), 0.0) + texture(tex, uv).rgb, 0.5);
}
"""


def test_code_becomes_a_group_and_a_material(enabled, tmp_path):
    bpy.ops.mesh.primitive_uv_sphere_add()
    ball = bpy.context.object
    file = tmp_path / "glow.glsl"
    file.write_text(CODE, encoding="utf-8")
    result = _run(file=str(file), objects=ball.name)
    assert result.ok, result.message
    out = result.outputs
    assert out["inputs"] == ["normal", "lightDir", "color", "tex", "uv", "gain"]
    group = bpy.data.node_groups[out["group"]]
    assert group.name == "glow" and out["nodes"] == len(group.nodes) > 5
    core = next(
        n for n in ball.data.materials[0].node_tree.nodes if n.type == "GROUP" and n.node_tree == group
    )
    assert core.inputs["normal"].is_linked and core.inputs["uv"].is_linked
    assert core.inputs["gain"].default_value == pytest.approx(0.5)
    assert core.inputs["color"].type == "RGBA" and core.outputs["Result Alpha"].type == "VALUE"
    assert {"color", "tex"} <= set(out["unconnected"])


def test_defaults_and_the_light_are_filled_in(enabled):
    bpy.ops.mesh.primitive_uv_sphere_add()
    ball = bpy.context.object
    code = "float4 f(float3 normal, float3 lightDir, float4 tint = float4(0.1, 0.2, 0.3, 0.4)) {"
    result = _run(code=code + " return tint * dot(normal, lightDir); }", objects=ball.name)
    assert result.ok and result.outputs["unconnected"] == [], result.message
    core = next(n for n in ball.data.materials[0].node_tree.nodes if n.type == "GROUP" and "tint" in n.inputs)
    assert core.inputs["lightDir"].is_linked
    assert core.inputs["tint Alpha"].default_value == pytest.approx(0.4)


def test_code_with_a_mistake_leaves_nothing_behind(enabled, tmp_path):
    before = len(bpy.data.node_groups), len(bpy.data.materials)
    assert "第 2 行" in _run(code="float f(float x) {\n return y; }").message
    assert not _run(code=" ").ok and not _run(file=str(tmp_path / "no.glsl")).ok
    (tmp_path / "blob.cso").write_bytes(bytes(range(128, 256)))
    assert "源代码" in _run(file=str(tmp_path / "blob.cso")).message
    assert (len(bpy.data.node_groups), len(bpy.data.materials)) == before
