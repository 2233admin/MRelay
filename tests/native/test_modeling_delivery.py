# SPDX-License-Identifier: GPL-3.0-only
"""Factory Blender only. Verify the Studio workflow survives staging and USD export."""
from pathlib import Path
import json
import sys
import tempfile
import bpy
from pxr import Usd

assert bpy.app.background
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'tools'))
import MRelay
from MRelay.production import studio
from MRelay import automation as run

MRelay.register()
ctx=bpy.context
wm=ctx.window_manager
cube=ctx.object
other=cube.copy()
other.name='ExcludedCutter'
ctx.collection.objects.link(other)
other.select_set(False)
with tempfile.TemporaryDirectory() as tmp:
    wm.mrelay.root=tmp
    cfg=wm.mr_run
    cfg.preview=cfg.use_rust=cfg.mesh_gate=cfg.isolated=False
    cfg.usd=True
    plan=dict(model=dict(source='selection',parts=[]),
              camera=dict(motion='keep',lens=50,frames=24,direction='forward'),
              light=dict(lighting='keep'),review=dict(decision='ready',reason=''))
    studio.stage_plan(ctx,plan,modeling=True)
    plan=json.loads(wm.mr_studio.proposal)
    assert plan['skill']=='mesh-workflow'
    job=run.start(ctx,plan,animate=False)
    assert job['mesh_gate']
    for role in job['steps']:
        run.step(ctx)
    assert job['geometry']['triangles']==12
    assert json.loads((job['folder']/'geometry.json').read_text('utf8'))['passed']
    stage=Usd.Stage.Open(str(job['folder']/'USD'/'Scene.usdc'))
    meshes=[str(p.GetPath()) for p in stage.Traverse() if p.GetTypeName()=='Mesh']
    assert len(meshes)==1 and 'ExcludedCutter' not in meshes[0],meshes
    del stage
    print('DELIVERY PASS',meshes)
MRelay.unregister()
