# SPDX-License-Identifier: GPL-3.0-only
"""Run with Python or Blender --background --factory-startup --python-exit-code 1 --python tests/test_skills.py."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

base = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(base))
import MRelay
from MRelay import skills
from MRelay.skills import content

try:
    import bpy
except ImportError:
    bpy = None


def check(root):
    expected = set(("scene-health-check uv-and-texture-baking animation-keyframes material-authoring "
                    "mesh-editing mesh-workflow node-graph-editing product-rendering render-troubleshooting "
                    "scene-replication ai-studio-asset-loader blender-scripting-guidelines "
                    "addon-development computer-use create-agent-content create-role "
                    "create-command-set create-workflow create-team").split())
    assert set(skills.names()) == expected
    assert all(skills.get_instructions(key) for key in expected)
    refs = [(k,r) for k in expected for r in skills.references(k)]
    assert len(refs)==10 and all(skills.get_reference(k,r) for k,r in refs)
    assert skills.expand("/scene-health-check inspect").endswith("inspect")
    assert {"mrelay_model_step","mrelay_pipeline_gate"} <= set(skills._get().resolve("mesh-workflow").allowed_tools)
    workflow = skills.expand("/mesh-workflow Body")
    assert "mrelay_pipeline_gate" in workflow[:1600] and workflow.endswith("Body")
    assert "mp.step" in skills.get_reference("mesh-workflow", "references/modeling-tools.md")
    assert skills.expand("$unknown") == "$unknown"
    calls=[]
    def on_reload(project, config):
        calls.append((project, config))
        if bpy:
            MRelay.mcp.reload_config(project,config)
    skills.set_reload_hook(on_reload)
    sample=root / "local" / "light-audit"
    sample.mkdir(parents=True)
    marker=root/"unexpected"
    (sample/"scripts").mkdir()
    (sample/"scripts"/"run.py").write_text(f"from pathlib import Path; Path({str(marker)!r}).touch()", encoding="utf8")
    (sample / "SKILL.md").write_text("---\nname: light-audit\ndescription: Audit\n---\nReview lamps",encoding="utf8")
    cfg={"skills":{"roots":["local"]},"agent":{"language":"zh"},"mcpServers":{"inactive":{"disabled":True}}}
    file=root/"agent_config.json"
    file.write_text(json.dumps(cfg),encoding="utf8")
    if bpy:
        wm=bpy.context.window_manager
        wm.mrelay.root=str(root)
        assert bpy.ops.mrelay.skills(action="RELOAD")=={"FINISHED"}
        ui=wm.mrelay_skills
        ui.selected=next(i for i,row in enumerate(ui.catalog) if row.key=="light-audit")
        assert bpy.ops.mrelay.skills(action="USE")=={"FINISHED"}
        assert wm.mr_chat.question=="Review lamps"
        wm.mr_chat.question=""
    else:
        skills.reload(root)
    assert calls==[(root,cfg)]
    if bpy:
        assert MRelay.mcp.agent==cfg["agent"] and not MRelay.mcp.config
    assert len(skills.names())==20 and skills.get_instructions("light-audit")=="Review lamps"
    file.write_text("{",encoding="utf8")
    try:
        skills.reload(root)
        raise AssertionError("invalid JSON accepted")
    except ValueError:
        pass
    assert len(skills.names())==20 and not marker.exists()
    file.write_text(json.dumps(cfg),encoding="utf8")
    docs=[
        dict(kind="command_set",id="checks",name="检查",commands=[
            dict(id="audit",name="审核",prompt="检查灯光",skill_ref="light-audit")]),
        dict(kind="role",id="light",name="灯光",mission="核对曝光",command_sets=["checks"]),
        dict(kind="team",id="crew",name="制作",goal="完成交付",members=[dict(role_id="light",slot="lead")]),
        dict(kind="workflow",id="review",name="审查",goal="审核",default_team_id="crew",
             stages=[dict(id="first",name="核验",goal="检查结果",review_required=True)])]
    for doc in docs:
        if bpy:
            wm.mr_chat.reply=json.dumps(doc,ensure_ascii=False)
            assert bpy.ops.mrelay.skills(action="SAVE")=={"FINISHED"}
        else:
            content.save(root,doc)
    assert len(list(content.catalog(root)))==4
    assert "核对曝光" in content.instructions(root,"review")
    assert "Review lamps" in content.instructions(root,"checks")
    if bpy:
        ui.item=next(i for i,row in enumerate(ui.items) if row.key=="review")
        assert bpy.ops.mrelay.skills(action="INSERT")=={"FINISHED"}
        assert "核对曝光" in wm.mr_chat.question
    try:
        content.save(root,docs[0])
        raise AssertionError("overwrote existing content")
    except FileExistsError:
        pass
    try:
        content.save(root,dict(docs[1],id="../outside"))
        raise AssertionError("invalid id")
    except ValueError:
        pass
    skills.reload(root,{"skills":{"enabled":False}},notify=False)
    assert not skills.names()
    skills.reload(root, {},notify=False)
    assert set(skills.names())==expected
    print("MRELAY_SKILLS_PASS 19 bundled, 10 references, reload, composer, content validation")


if bpy:
    MRelay.register()
    if skills not in MRelay.modules:
        skills.register()
try:
    with TemporaryDirectory(dir=base/"tests") as tmp:
        check(Path(tmp).resolve())
finally:
    if bpy:
        if skills not in MRelay.modules:
            skills.unregister()
        MRelay.unregister()
