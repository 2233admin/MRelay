from pathlib import Path
import sys,bpy,os,subprocess,shutil
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import tablet as pen
MRelay.register()
try:
    url=pen.start()
    subprocess.run([shutil.which('node'),str(Path(__file__).with_name('tablet_ui.cjs'))],env={**os.environ,'MR_PEN_URL':url},check=True,timeout=30)
    pen._pump()
    names=pen.status()['completed']
    assert len(names)==1
    obj=bpy.data.objects[names[0]]
    points=obj.data.splines[0].points
    assert len(points)>=10 and points[0].co.x<0<points[-1].co.x and points[-1].co.y<0<points[0].co.y
finally:
    MRelay.unregister()
print('PEN UI PASS')
