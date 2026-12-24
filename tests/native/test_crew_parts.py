# SPDX-License-Identifier: GPL-3.0-only
"""blender -b --factory-startup --python-exit-code 1 -P tests/test_crew_parts.py [-- --local]"""
import json
import math
from pathlib import Path
import sys
import tempfile
import time

import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay as m
from MRelay.production import crew


def check_mesh(ob,part,origin):
    assert ob.type=='MESH' and ob.data.polygons
    assert (ob.location-origin-Vector(part['position'])).length<1e-4
    coords=[v.co for v in ob.data.vertices]
    for i in range(3):
        extent=max(v[i] for v in coords)-min(v[i] for v in coords)
        assert abs(extent-part['size'][i])<1e-4,(extent,part)
        assert abs(ob.rotation_euler[i]-math.radians(part['rotation'][i]))<1e-4
        assert abs(ob.active_material.diffuse_color[i]-part['color'][i])<1e-5


def execute(plan):
    ctx=bpy.context
    origin=ctx.scene.cursor.location.copy()
    cfg=ctx.window_manager.mr_run
    cfg.isolated=True
    cfg.preview=cfg.usd=False
    m.automation.validate(plan)
    job=m.automation.start(ctx,plan,animate=False)
    for _ in range(20):
        if m.automation.active is None:
            break
        m.automation.step(ctx)
    assert m.automation.active is None
    parts=plan['model']['parts']
    assert len(job['objects'])==len(parts)
    for ob,p in zip(job['objects'],parts):
        check_mesh(ob,p,origin)
    print('APPROVED_GEOMETRY_PASS',len(parts))


def submit(goal,team=False):
    wm=bpy.context.window_manager
    st=wm.mr_studio
    st.proposal=''
    st.brief=goal
    st.team=team
    before=len(bpy.data.objects)
    m.studio.start(bpy.context,'plan')
    bpy.app.timers.unregister(m.studio.tick)
    while m.studio.tick() is not None:
        time.sleep(.1)
    assert before==len(bpy.data.objects)
    assert st.proposal,st.status
    return json.loads(st.proposal)


def main():
    with tempfile.TemporaryDirectory() as root:
        ctx=bpy.context
        ctx.window_manager.mrelay.root=root
        ctx.scene.cursor.location=(2,7,3)
        goal=('新建 16 个蓝色圆柱，半径 0.25 米，高度 2 米，沿 X 轴排列，中心距 1.5 米；'
              '生成长方体，尺寸 2×3×4，位置 (1, 2, 3)，旋转 (0, 0, 45)，颜色 #123456；'
              '创建一个球体，半径 20 厘米；新建红色圆锥；新建圆环，尺寸 1×1×0.25')
        assert crew._literal_model(goal),[crew._literal_clause(t) for t in goal.split('；')]
        plan=submit(goal)
        parts=plan['model']['parts']
        assert len(parts)==20 and parts[0]['size']==[.5,.5,2]
        assert parts[15]['position'][0]-parts[0]['position'][0]==22.5
        assert parts[16]['rotation']==[0,0,45] and parts[17]['size']==[.4]*3
        assert parts[18]['color']==[1,0,0]
        execute(plan)
        assert crew._literal_model('用选中物体做灯光测试') is None
        try:
            crew.plan('创建 257 个立方体')
        except ValueError:
            pass
        else:
            raise AssertionError('unsafe count accepted')
        execute(submit('创建 256 个蓝色立方体，边长 0.2 米，沿 Y 轴等距排列，中心距 0.5 米'))
        if '--local' in sys.argv:
            plan=submit('用基础几何体新建一张圆桌，圆柱形的桌面配四根支腿。只建模，不要相机或灯光。')
            print('LOCAL PARTS',[(p['shape'],p['size']) for p in plan['model']['parts']])
            assert plan['model']['source']=='create'
            assert len(plan['model']['parts'])>=5
            parts=plan['model']['parts']
            plate=max(parts,key=lambda p:p['size'][0])
            assert plate['shape']=='cylinder' and plate['size'][0]==plate['size'][1]
            for leg in parts:
                if leg is not plate:
                    assert math.isclose(leg['position'][2]+leg['size'][2]/2,
                                        plate['position'][2]-plate['size'][2]/2)
                    assert math.hypot(*leg['position'][:2])<plate['size'][0]/2
            execute(plan)


m.register()
try:
    main()
finally:
    m.unregister()
