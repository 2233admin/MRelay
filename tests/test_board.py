import bpy,sys
from pathlib import Path
from tempfile import TemporaryDirectory
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import MRelay
from MRelay import board
MRelay.register()
manual = not hasattr(bpy.types.Scene, "mrelay_board")
if manual:
    board.register()
def do(cmd, item=""):
    assert bpy.ops.mrelay.board(action=cmd,item=item)=={'FINISHED'},cmd
try:
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        wm=bpy.context.window_manager.mrelay
        scene=bpy.context.scene
        area = next(a for a in bpy.context.screen.areas if a.type == 'VIEW_3D')
        region = next(r for r in area.regions if r.type == 'WINDOW')
        with bpy.context.temp_override(area=area,region=region):
            area.spaces.active.region_3d.view_perspective = 'PERSP'
            previous = scene.camera
            do("capture")
            assert scene.camera != previous
            do("camera", previous.name)
            assert scene.camera == previous
        wm.prompt = "茶杯"
        do("save")
        wm.prompt = ""
        img=bpy.data.images.new('Test',width=32,height=16)
        img.filepath_raw=str(Path(folder)/'a.png')
        img.file_format='PNG'
        img.save()
        scene.mrelay_board.file=img.filepath_raw
        do('new')
        sheet=bpy.context.scene
        assert sheet != scene and sheet.mrelay_board.origin == scene
        tree = MRelay.space_map.sync()
        assert any(link.from_node.scene_ref == scene and link.to_node.scene_ref == sheet for link in tree.links)
        sheet.mrelay_board.file=img.filepath_raw
        do("add")
        do("arrange")
        assert sheet.camera.data.type=='ORTHO' and len(sheet.objects)==3
        assert len({o.location.x for o in sheet.objects if o.type=='MESH'})==2
        do("camera", sheet.camera.name)
        do("use",scene.name)
        assert wm.prompt=="茶杯"
        do("go",scene.name)
        try:
            board.link_origin(scene,sheet)
            raise AssertionError("cycle")
        except ValueError:
            pass
        file=str(Path(folder)/"test.blend")
        bpy.ops.wm.save_as_mainfile(filepath=file,copy=True)
        bpy.ops.wm.open_mainfile(filepath=file,load_ui=False)
        assert bpy.context.scene.mrelay_board.cards[0].body=="茶杯"
        assert any(s.mrelay_board.origin==bpy.context.scene for s in bpy.data.scenes)
        do("remove")
        print("MRELAY_BOARD_PASS")
finally:
    if manual:
        board.unregister()
    MRelay.unregister()
