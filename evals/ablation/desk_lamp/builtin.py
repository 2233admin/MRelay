# SPDX-License-Identifier: GPL-3.0-only
"""Arm C: Blender's own capabilities through builtin.run. python builtin.py PROJECT"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client import Client

c = Client(sys.argv[1])
tilt, head = 0.35, [0.10, 0, 0.46]
parts = ["Base", "ArmLower", "ArmUpper", "Joint", "Shade", "Bulb"]
bulb = [head[0] + 0.075 * math.sin(tilt), 0, head[2] - 0.075 * math.cos(tilt)]


def lathe(name, profile, segments, at):
    screw = {"steps": segments, "render_steps": segments, "use_merge_vertices": True, "merge_threshold": 1e-5}
    return [
        {"mesh": {"verts": [[r, 0, z] for r, z in profile]}, "name": name, "at": at},
        {"modifier": "SCREW", "on": name, "set": screw, "apply": True},
    ]


steps = [
    {"op": "object.delete", "on": ["Cube"]},
    {"op": "mesh.primitive_cylinder_add", "args": {"vertices": 64, "radius": 0.09, "depth": 0.022, "location": [0, 0, 0.011]}, "name": "Base"},
    {"op": "mesh.bevel", "on": "Base", "select": {"sharp": 60}, "args": {"offset": 0.003, "segments": 3}},
    {"curve": {"points": [[0, 0, 0.018], [-0.10, 0, 0.30]], "radius": 0.006}, "name": "ArmLower"},
    {"curve": {"points": [[-0.10, 0, 0.30], head], "radius": 0.006}, "name": "ArmUpper"},
    {"op": "object.convert", "on": ["ArmLower", "ArmUpper"], "args": {"target": "MESH"}},
    {"op": "mesh.primitive_uv_sphere_add", "args": {"segments": 32, "ring_count": 16, "radius": 0.014, "location": [-0.10, 0, 0.30]}, "name": "Joint"},
    *lathe("Shade", [(0.022, 0), (0.075, -0.12)], 64, head),
    {"op": "mesh.edge_face_add", "on": "Shade", "select": {"box": [[0.07, -0.03, 0.459], [0.13, 0.03, 0.461]]}},
    {"modifier": "SOLIDIFY", "on": "Shade", "set": {"thickness": 0.002, "use_even_offset": True}, "apply": True},
    {"op": "transform.rotate", "on": "Shade", "mode": "OBJECT", "args": {"value": tilt, "orient_axis": "Y"}},
    {"op": "mesh.primitive_uv_sphere_add", "args": {"segments": 32, "ring_count": 16, "radius": 0.026, "location": bulb}, "name": "Bulb"},
    *({"op": "uv.smart_project", "on": n, "args": {"island_margin": 0.01}} for n in parts),
    {"op": "object.shade_auto_smooth", "on": parts, "args": {"angle": 0.6}},
    {"material": "Black", "on": ["Base", "Joint"], "set": {"Base Color": [0.03, 0.03, 0.035], "Roughness": 0.45}},
    {"material": "Steel", "on": ["ArmLower", "ArmUpper"], "set": {"Base Color": [0.6, 0.6, 0.62], "Metallic": 1, "Roughness": 0.25}},
    {"material": "Red", "on": "Shade", "set": {"Base Color": [0.55, 0.05, 0.03], "Roughness": 0.35}},
    {"material": "Glow", "on": "Bulb", "set": {"Base Color": [1, 0.85, 0.6], "Emission Color": [1, 0.85, 0.6], "Emission Strength": 4}},
]  # fmt: skip
c.request("tools/list", {})
c.call("builtin.run", steps=json.dumps(steps))
c.call("model.gate", names=json.dumps(parts), require_uv=True, require_materials=True)
# The gate reports open boundaries: curve caps are not welded after conversion.
c.call("builtin.run", steps=json.dumps([{"op": "mesh.remove_doubles", "on": n} for n in ("ArmLower", "ArmUpper")]))
c.call("model.gate", names=json.dumps(parts), require_uv=True, require_materials=True)
print(f"调用 {c.calls}，失败 {c.errors}，发送 {c.sent}，接收 {c.received} 字符")
