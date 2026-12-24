import bpy,sys,math
from types import SimpleNamespace
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import canvas_draw as canvas
w,h=256,128
img=bpy.data.images.new('canvas_test',w,h,alpha=True,float_buffer=True)
img.pixels[:]=[.1,.2,.3,1.]*(w*h)
img.update()
img.pack()
ctx=SimpleNamespace(region=SimpleNamespace(width=512,height=512))
assert canvas.fit(ctx,img)==(0,128,512,256)
ctx.region.width=w
ctx.region.height=h
notes=[dict(kind='pen',color='#ff0000',points=[[.1,.5,.1],[.9,.5,1]],width=.15),
       dict(kind='erase',points=[[.5,.5,1]],width=.1),
       dict(kind='text',points=[[.25,.7,1]],text='Ink',color='#00ff00',width=.22)]
r=canvas.raster(w,h,notes)
assert r[64,128].sum()==0 and r[64,210,0]==1
assert r[:,200,3].sum()>r[:,40,3].sum()
assert r[90:,:,1].max()>.5
print('CANVAS RASTER PASS',flush=True)
if not bpy.app.background:
    import gpu
    from mathutils import Matrix
    canvas.clear()
    off=gpu.types.GPUOffScreen(w,h)
    try:
        with off.bind(),gpu.matrix.push_pop(),gpu.matrix.push_pop_projection():
            gpu.matrix.load_matrix(Matrix.Identity(4))
            gpu.matrix.load_projection_matrix(Matrix(((2/w,0,0,-1),(0,2/h,0,-1),(0,0,1,0),(0,0,0,1))))
            fb=gpu.state.active_framebuffer_get()
            fb.clear(color=(0,0,0,1))
            canvas.draw(ctx,img,notes[:1])
            canvas.draw(ctx,img,notes)
            assert fb.read_color(210,64,1,1,4,0,'FLOAT')[0][0][0]>.95
            assert fb.read_color(128,64,1,1,4,0,'FLOAT')[0][0][2]>.2
            canvas.draw(ctx,img,notes)
            print('CANVAS GPU PASS',flush=True)
    finally:
        canvas.clear()
        off.free()
    import os
    if os.getenv('MRELAY_ISOLATED_DRAW_TEST')=='1':
        bpy.ops.wm.quit_blender()
