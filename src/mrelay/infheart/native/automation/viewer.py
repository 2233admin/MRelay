# SPDX-License-Identifier: GPL-3.0-only
"""Blender is launched with --factory-startup --disable-autoexec for this viewer."""
import bpy,json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
from timeline import Timeline

class Viewer:
    def __init__(self,root):
        self.root=Path(root)
        self.frames=json.loads((self.root/'frames.json').read_text(encoding='utf8'))
        self.scenes={}
        self.index=-1
        self.practice=None
        self.paused=False
        self.deadline=0
        labels=tuple(x['role'] for x in self.frames)
        self.tl=Timeline((),labels,tuple(2.*i for i in range(len(labels))),len(labels)*2.)

    def show(self,index):
        index=max(0,min(index,len(self.frames)-1))
        info=self.frames[index]
        if index not in self.scenes:
            path=self.root/f'{index:04}.blend'
            with bpy.data.libraries.load(str(path),link=False) as (src,dst):
                if info['scene'] not in src.scenes:raise ValueError('场景快照缺失')
                dst.scenes=[info['scene']]
            self.scenes[index]=dst.scenes[0]
        scene=self.scenes[index]
        win=bpy.context.window
        win.scene=scene
        self.index=index
        self.deadline=time.monotonic()+self.tl.at(index+1)-self.tl.at(index)
        for area in win.screen.areas:
            if area.type!='VIEW_3D':continue
            space=area.spaces.active
            space.shading.color_type='MATERIAL'
            if scene.camera:
                space.camera=scene.camera
                space.region_3d.view_perspective='CAMERA'
            elif not bpy.app.background:
                region=next(r for r in area.regions if r.type=='WINDOW')
                with bpy.context.temp_override(window=win,area=area,region=region):
                    space.region_3d.view_perspective='PERSP'
                    bpy.ops.view3d.view_all()
            area.tag_redraw()

    def advance(self):
        if not self.paused and time.monotonic()>=self.deadline:
            if self.index+1>=len(self.frames):self.paused=True
            else:self.show(self.index+1)
        return .15

class Control(bpy.types.Operator):
    bl_idname='mrelay.native_viewer_control'
    bl_label='回放控制'
    action:bpy.props.IntProperty()
    def execute(self,ctx):
        if self.action==2:
            viewer.paused=True
            viewer.practice=max(1,viewer.index)
            viewer.show(viewer.practice-1)
            bpy.ops.scene.new(type='FULL_COPY')
        elif self.action==3:
            viewer.show(viewer.practice)
            viewer.practice=None
        elif self.action==-2:
            viewer.paused=False
            viewer.show(0)
        elif self.action==0:
            viewer.paused=not viewer.paused
            viewer.deadline=time.monotonic()+2
        else:
            viewer.paused=True
            viewer.show(viewer.index+self.action)
        return {'FINISHED'}

def header(self,ctx):
    row=self.layout.row(align=True)
    if viewer.practice is not None:
        row.label(text='练习 · '+viewer.tl.clips[viewer.practice])
        row.operator('mrelay.native_viewer_control',text='查看这步结果').action=3
        return
    row.label(text=f'回放  {viewer.index+1}/{len(viewer.frames)}  {viewer.tl.clips[viewer.index]}')
    for action,icon in [(-2,'FILE_REFRESH'),(-1,'PREV_KEYFRAME'),(0,'PLAY' if viewer.paused else 'PAUSE'),(1,'NEXT_KEYFRAME')]:
        row.operator('mrelay.native_viewer_control',text='',icon=icon).action=action
    if len(viewer.frames)>1:
        row.operator('mrelay.native_viewer_control',text='换我试试').action=2

def launch():
    viewer.show(0)
    bpy.utils.register_class(Control)
    bpy.types.VIEW3D_HT_header.prepend(header)
    km=bpy.context.window_manager.keyconfigs.addon.keymaps.new(name='3D View',space_type='VIEW_3D')
    for key,action in [('LEFT_ARROW',-1),('RIGHT_ARROW',1),('SPACE',0)]:
        km.keymap_items.new(Control.bl_idname,key,'PRESS',head=True).properties.action=action
    bpy.app.timers.register(viewer.advance)

if __name__=='__main__':
    viewer=Viewer(sys.argv[sys.argv.index('--')+1])
    bpy.context.preferences.view.show_splash=False
    bpy.app.timers.register(launch,first_interval=.6)
