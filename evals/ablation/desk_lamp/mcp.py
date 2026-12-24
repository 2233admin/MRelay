# SPDX-License-Identifier: GPL-3.0-only
"""Arm B: MCP tools only. python mcp.py PROJECT (served by tools/headless.py --allow-edits --save lamp.blend)"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from client import Client

c = Client(sys.argv[1])
spec=dict(items=[
 dict(name='Base',shape='cylinder',size=[.18,.18,.022],location=[0,0,.011],color=[.05,.05,.06]),
 dict(name='ArmLower',shape='cylinder',size=[.012,.012,.30],location=[-.05,0,.165],rotation=[0,-.33,0],color=[.6,.6,.62]),
 dict(name='Joint',shape='sphere',size=[.03,.03,.03],location=[-.099,0,.307],color=[.05,.05,.06]),
 dict(name='ArmUpper',shape='cylinder',size=[.012,.012,.26],location=[.004,0,.383],rotation=[0,.93,0],color=[.6,.6,.62]),
 dict(name='Shade',shape='cone',size=[.15,.15,.13],location=[.125,0,.43],color=[.75,.12,.06]),
 dict(name='ShadeCutter',shape='cone',size=[.144,.144,.125],location=[.125,0,.4245]),
 dict(name='Bulb',shape='sphere',size=[.05,.05,.05],location=[.125,0,.40],color=[1,.9,.7])])
names = json.dumps(["Base", "ArmLower", "Joint", "ArmUpper", "Shade", "Bulb"])
c.call("build.apply", spec=json.dumps(spec))
c.call("model.step", tool="boolean", params=json.dumps({"target": "Shade", "source": "ShadeCutter", "mode": "DIFFERENCE"}))
c.call("model.select", names='["Base"]')
c.call("geometry.add_modifier", kind="BEVEL", bevel=0.003)
c.call("model.gate", names=names, require_uv=True, require_materials=True)
c.call("model.select", names=names)
c.call("shots.create_shot", mode="static", lens=70, azimuth=0.6, elevation=0.26)
c.call("lighting.three_point", subject="ArmUpper")
c.call("observe.render", size=768)
print(f"调用 {c.calls}，失败 {c.errors}，发送 {c.sent}，接收 {c.received} 字符")
