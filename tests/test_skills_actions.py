# SPDX-License-Identifier: GPL-3.0-only
"""Run from a Blender 5.3 factory startup background session."""
import json
import re
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import bpy

base = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import MRelay
from MRelay.skills import actions, names


def active(obj):
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active=obj


def run(key, **kwargs):
    assert actions.available(key)
    result=bpy.ops.mrelay.skill_action(key=key,approved=True,**kwargs)
    assert result=={"FINISHED"},(key,bpy.context.window_manager.mrelay_skills.status)
    return bpy.context.active_object


MRelay.register()
try:
    with TemporaryDirectory(dir=base / "tests") as root:
        ctx=bpy.context
        wm=ctx.window_manager
        wm.mrelay.root=root
        ui=wm.mrelay_skills
        scene=ctx.scene
        cube=scene.objects["Cube"]
        active(cube)
        original=(len(cube.data.uv_layers),len(cube.modifiers),cube.active_material,
                  list(cube.matrix_world.translation),cube.animation_data)
        assert len([name for name in names() if actions.available(name)])==17
        assert not actions.available("computer-use")
        assert not actions.available("addon-development")
        count=len(scene.objects)
        assert bpy.ops.mrelay.skill_action(key="mesh-editing")=={"CANCELLED"}
        assert len(scene.objects)==count
        run("mesh-workflow")
        gate=json.loads(Path(ui.last_file).read_text(encoding="utf8"))
        assert gate["routing"]["next"]=="accept" and gate["operation"]["names"]==[cube.name]
        assert gate["triangles"]==12
        cube.scale.x=-1
        run("scene-health-check")
        data=json.loads(Path(ui.last_file).read_text(encoding="utf8"))
        assert re.fullmatch(r"\d{8}-\d{6}-\d{6}\.json",Path(ui.last_file).name)
        assert cube.name in data["issues"]["negative_scale"] and "example" not in data
        cube.scale.x=1
        ctx.view_layer.update()
        camera=scene.camera
        scene.camera=None
        run("render-troubleshooting")
        assert "相机" in ui.status
        scene.camera=camera
        run("blender-scripting-guidelines")
        assert json.loads(Path(ui.last_file).read_text(encoding="utf8"))["active"]==cube.name
        obj=run("uv-and-texture-baking")
        assert obj!=cube and obj.data!=cube.data and obj.hide_render
        assert len(obj.data.uv_layers)==original[0]+1
        assert obj.data.uv_layers.active.name.startswith("MRelay")
        coords=[tuple(loop.uv) for loop in obj.data.uv_layers.active.data]
        assert len(set(coords))>=4 and all(-.001 <= v <= 1.001 for pair in coords for v in pair)
        active(cube)
        obj=run("material-authoring",metallic=.6,roughness=.22)
        assert obj.active_material!=cube.active_material
        shader=next(n for n in obj.active_material.node_tree.nodes if n.type=="BSDF_PRINCIPLED")
        assert abs(shader.inputs["Metallic"].default_value-.6)<.0001
        active(cube)
        obj=run("node-graph-editing")
        tree=obj.active_material.node_tree
        assert {"TEX_COORD","MAPPING","TEX_NOISE","VALTORGB"} <= {n.type for n in tree.nodes}
        assert len(tree.links)==5
        active(cube)
        obj=run("animation-keyframes",duration=10,displacement=(1,0,2))
        scene.frame_set(1)
        start=obj.location.copy()
        scene.frame_set(11)
        assert abs(obj.location.z-start.z-2)<.001 and abs(obj.location.x-start.x-1)<.001
        scene.frame_set(1)
        for modifier in ("BEVEL","TRIANGULATE","DECIMATE","SUBSURF"):
            active(cube)
            obj=run("mesh-editing",modifier=modifier)
            assert obj.modifiers[-1].type==modifier
        assert original==(len(cube.data.uv_layers),len(cube.modifiers),cube.active_material,
                         list(cube.matrix_world.translation),cube.animation_data)
        active(cube)
        scene.render.engine="CYCLES"
        scene.cycles.samples=1
        scene.cycles.use_denoising=False
        scene.render.resolution_x=scene.render.resolution_y=64
        scene.render.resolution_percentage=100
        run("product-rendering")
        image=Path(ui.last_file)
        assert image.read_bytes().startswith(b"\x89PNG") and wm.mrelay.history
        board=run("scene-replication",filepath=str(image))
        assert ctx.scene!=scene and board["mrelay_picture"]
        ctx.window.scene=scene
        run("ai-studio-asset-loader")
        assert ctx.scene!=scene and len(ctx.scene.objects)==1
        ctx.window.scene=scene
        docs=[
            dict(id="check",kind="command_set",name="检查",commands=[dict(id="inspect",name="检查",prompt="核对")]),
            dict(id="lead",kind="role",name="审核",mission="审核结果"),
            dict(id="team",kind="team",name="复核",goal="验收",members=[dict(role_id="lead",slot="lead")]),
            dict(id="review",kind="workflow",name="审核",goal="复核",stages=[dict(id="inspect",name="检查",goal="验收")]),
            dict(id="other",kind="role",name="制作",mission="完成制作")]
        for key,doc in zip(("create-command-set","create-role","create-team","create-workflow","create-agent-content"),docs):
            wm.mr_chat.reply=json.dumps(doc,ensure_ascii=False)
            run(key)
            assert json.loads(Path(ui.last_file).read_text(encoding="utf8"))==doc
        assert bpy.ops.mrelay.skill_action(key="create-agent-content",approved=True)=={"CANCELLED"}
        active(cube)
        count=len(scene.objects)
        bpy.ops.ed.undo_push(message="Before skill")
        run("mesh-editing",modifier="SUBSURF")
        assert len(scene.objects)==count+1
        bpy.ops.ed.undo_push(message="After skill")
        assert bpy.ops.ed.undo()=={"FINISHED"}
        assert len(bpy.context.scene.objects)==count
        print("MRELAY_SKILL_ACTIONS_PASS 17 native actions, originals preserved")
finally:
    MRelay.unregister()
