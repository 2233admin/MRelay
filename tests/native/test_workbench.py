# SPDX-License-Identifier: GPL-3.0-only
"""Run with blender -b --factory-startup --python-exit-code 1 -P tests/test_workbench.py"""
import sys,tempfile
from pathlib import Path
from types import SimpleNamespace
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay as m
from MRelay.workbench import press,field
from MRelay.workbench.floating_panel import panel_clamp
from MRelay.workbench.composer_layout import composer_layout

def main(ctx):
    wm=ctx.window_manager
    st=wm.mr_studio
    panel=SimpleNamespace(small=False,page=0)
    assert st.floating and st.panel_zoom==100
    assert not st.brief and not st.team and not st.demo
    assert panel_clamp((-10,900),(420,534),(0,0,1000,800),margin=10)==(10,256)
    assert composer_layout(388,30,190,106,96,side_buttons=2).inner_width==364
    assert field(wm)[1]=='brief'
    for key in ('team','demo','speed','role:camera','min'):
        press(ctx,panel,key)
    assert st.team and st.demo and st.speed=='2' and st.recipient=='camera' and panel.small
    press(ctx,panel,'min')
    press(ctx,panel,'tab:SKILLS')
    ui=wm.mrelay_skills
    assert field(wm)[1]=='query' and len(ui.catalog)==19
    press(ctx,panel,'next')
    assert panel.page==1
    idx=next(i for i,row in enumerate(ui.catalog) if row.key=='scene-health-check')
    press(ctx,panel,'skill:'+str(idx))
    press(ctx,panel,'link')
    assert st.section=='PLAN' and st.skill=='scene-health-check'
    press(ctx,panel,'tab:SKILLS')
    press(ctx,panel,'use')
    assert st.section=='CHAT' and wm.mr_chat.question and field(wm)[1]=='question'
    press(ctx,panel,'tab:TIMER')
    assert wm.mr_schedule.snapshot=='[]'
    press(ctx,panel,'tab:PLAN')
    assert not st.brief
    print('WORKBENCH_PASS')

if __name__=='__main__':
    assert bpy.app.background
    m.register()
    try:
        with tempfile.TemporaryDirectory() as d:
            bpy.context.window_manager.mrelay.root=d
            main(bpy.context)
    finally:
        # Blender retains WindowManager values across re-registration in the same process.
        st=bpy.context.window_manager.mr_studio
        for key in ('team','demo','speed','recipient'):
            st.property_unset(key)
        m.unregister()
