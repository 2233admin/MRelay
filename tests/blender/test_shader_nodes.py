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
    ],
)
def test_mistakes_name_their_line(enabled, code, line, says):
    t = toon_nodes._Tree(bpy.data.node_groups.new("shader", "ShaderNodeTree"))
    x = t.node("ShaderNodeValue").outputs[0]
    with pytest.raises(shader_lang.ShaderError, match=f"第 {line} 行.*{says}"):
        shader_nodes.draw(t, code, x=x)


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


def test_code_with_a_mistake_leaves_nothing_behind(enabled, tmp_path):
    before = len(bpy.data.node_groups), len(bpy.data.materials)
    assert "第 2 行" in _run(code="float f(float x) {\n return y; }").message
    assert not _run(code=" ").ok and not _run(file=str(tmp_path / "no.glsl")).ok
    (tmp_path / "blob.cso").write_bytes(bytes(range(128, 256)))
    assert "源代码" in _run(file=str(tmp_path / "blob.cso")).message
    assert (len(bpy.data.node_groups), len(bpy.data.materials)) == before
