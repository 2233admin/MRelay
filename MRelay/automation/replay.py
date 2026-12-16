# SPDX-License-Identifier: GPL-3.0-only
"""Record native snapshots only for demonstrations. The viewer runs in its own process."""
import bpy, json, subprocess, sys, time
from pathlib import Path

def capture(ctx,job,role):
    if not job.get('recording'):return
    try:
        folder=job['folder']/'replay'
        folder.mkdir(exist_ok=True)
        frames=job['snapshots']
        target=folder/f'{len(frames):04}.blend'
        bpy.data.libraries.write(str(target),{ctx.scene},path_remap='ABSOLUTE',fake_user=True,compress=True)
        frames.append(dict(scene=ctx.scene.name,role=role or '开始',file=target.name))
        tmp=folder/'frames.tmp'
        tmp.write_text(json.dumps(frames,ensure_ascii=False),encoding='utf8')
        tmp.replace(folder/'frames.json')
    except Exception as e:
        job['recording']=False
        job['replay_error']=str(e)

def begin(ctx,job,role):
    job.update(recording=ctx.window_manager.mr_studio.demo,snapshots=[])
    capture(ctx,job,'')
    from .transport import player
    player.bind(job if job['recording'] else None)

def finish(ctx,job,role):
    if job.get('replay_error'):
        ctx.window_manager.mr_run.status+=' · 回放记录失败 '+job['replay_error']

def folder(ctx):
    dst=ctx.window_manager.mr_run.destination
    return Path(dst)/'replay' if dst else None

class MR_OT_replay(bpy.types.Operator):
    bl_label='全程回放'
    bl_idname='mrelay.replay'
    def execute(self,ctx):
        root=folder(ctx)
        if not root or not (root/'frames.json').is_file():return {'CANCELLED'}
        subprocess.Popen([bpy.app.binary_path,'--factory-startup','--disable-autoexec',
            '--offline-mode','--python',str(Path(__file__).with_name('viewer.py')),'--',str(root)])
        return {'FINISHED'}

class MR_PT_replay(bpy.types.Panel):
    bl_space_type='VIEW_3D'
    bl_region_type='UI'
    bl_category='MRelay'
    bl_label='演示回放'
    @classmethod
    def poll(cls,ctx):
        from .. import automation
        root=folder(ctx)
        return not automation.active and root is not None and (root/'frames.json').is_file()
    def draw(self,ctx):
        self.layout.operator('mrelay.replay',icon='PLAY')

def register():
    from . import transport
    transport.register()
    from .. import automation
    if not hasattr(automation,'hooks'):automation.hooks={}
    automation.hooks.update(start=begin,after=capture,end=finish)
    for c in (MR_OT_replay,MR_PT_replay):bpy.utils.register_class(c)

def unregister():
    from . import transport
    transport.unregister()
    from .. import automation
    for k in ('start','after','end'):automation.hooks.pop(k,None)
    for c in (MR_PT_replay,MR_OT_replay):bpy.utils.unregister_class(c)
