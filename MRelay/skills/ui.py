# SPDX-License-Identifier: GPL-3.0-only
"""Native Blender catalogue, reader and deliberate handoff to the chat composer."""
import json
import re
import unicodedata

import bpy
from bpy.props import BoolProperty, CollectionProperty, IntProperty, PointerProperty, StringProperty

from .. import project
from . import actions, content, get_instructions, get_reference, references, reload, _get


class MRSkillRow(bpy.types.PropertyGroup):
    key: StringProperty()
    detail: StringProperty()


def _changed(ui, ctx):
    ui.reference=0
    ui.page=1
    ui.full=False
    ui.show_refs=False


def _matches(row, query):
    haystack=(row.name + " " + row.key).casefold()
    return all(word in haystack for word in query.casefold().replace("_","-").split())


def _filter(ui, ctx):
    if 0 <= ui.selected < len(ui.catalog) and _matches(ui.catalog[ui.selected],ui.query):
        return
    ui.selected=next((i for i,row in enumerate(ui.catalog) if _matches(row,ui.query)),0)


class MR_UL_skills(bpy.types.UIList):
    def draw_item(self,context,layout,data,item,icon,active_data,active_propname,index):
        layout.label(text=item.name,translate=False)

    def filter_items(self,context,data,propname):
        return ([self.bitflag_filter_item if _matches(row,data.query) else 0
                 for row in getattr(data,propname)], [])


class MRSkills(bpy.types.PropertyGroup):
    catalog: CollectionProperty(type=MRSkillRow)
    query: StringProperty(name="搜索技能", update=_filter, options={"TEXTEDIT_UPDATE"})
    full: BoolProperty(default=False)
    show_refs: BoolProperty(default=False)
    library: BoolProperty(default=False)
    selected: IntProperty(min=0, update=_changed)
    reference: IntProperty(min=0, update=lambda self,ctx: setattr(self, "page", 1))
    page: IntProperty(min=1,default=1)
    items: CollectionProperty(type=MRSkillRow)
    item: IntProperty(min=0, update=lambda self,ctx: setattr(self, "stage", 1))
    stage: IntProperty(name="阶段或指令序号", min=1, max=64, default=1)
    status: StringProperty()
    last_file: StringProperty()
    root: StringProperty()


def sync(ui, root=None):
    ui.catalog.clear()
    ui.items.clear()
    for skill in _get().definitions():
        row = ui.catalog.add()
        row.name = skill.metadata.get("display_name", skill.name)
        row.detail, row.key = skill.description, skill.identifier
    if root:
        for doc in content.catalog(root):
            row = ui.items.add()
            row.key = doc["id"]
            row.name = content.KINDS[doc["kind"]] + " · " + doc["name"]
            row.detail = str(len(doc.get("commands", doc.get("stages", []))))
    ui.root = str(root or "")
    ui.selected = ui.item = 0
    _filter(ui,None)


def _read(ui):
    key = ui.catalog[ui.selected].key
    refs = references(key)
    if not ui.reference:
        return get_instructions(key), refs, key
    name = refs[ui.reference-1]
    return get_reference(key, name), refs, name


def _attach(wm, text):
    chat = getattr(wm, "mr_chat", None)
    if not chat:
        raise ValueError("对话模块尚未启用")
    combined = (text + "\n\n" + chat.question).strip()
    if len(combined)>8192:
        raise ValueError("超过对话输入上限，请复制需要的部分")
    chat.question = combined
    if hasattr(wm.mr_studio,"section"):
        wm.mr_studio.section = "CHAT"


class MR_OT_skills(bpy.types.Operator):
    bl_idname = "mrelay.skills"
    bl_label = "管理技能"
    action: StringProperty()
    index: IntProperty()

    def invoke(self, context, event):
        if self.action == "SAVE":
            return context.window_manager.invoke_confirm(self, event, title="将当前对话回复保存到项目内容库？")
        return self.execute(context)

    def execute(self, context):
        wm = context.window_manager
        ui = wm.mrelay_skills
        try:
            root = project(wm.mrelay)
            action = self.action
            ui.last_file=""
            if action == "RELOAD":
                reload(root)
                sync(ui,root)
                issues = [v["error"] for v in _get().snapshot() if not v["valid"]]
                ui.status = f"已载入 {len(ui.catalog)} 项技能"
                if issues:
                    ui.status += f" · {len(issues)} 项无效 · " + issues[0][:120]
            elif ui.root and str(root)!=ui.root:
                raise ValueError("项目已切换，请先重载")
            elif action == "READ":
                ui.reference = self.index
                ui.full = True
            elif action == "PAGE":
                ui.page = max(1,self.index)
            elif action == "PLAN":
                wm.mr_studio.skill = ui.catalog[ui.selected].key
                if hasattr(wm.mr_studio,"section"):
                    wm.mr_studio.section = "PLAN"
                ui.status = ""
            elif action == "COPY":
                wm.clipboard = _read(ui)[0]
                ui.status = "已复制"
            elif action == "USE":
                _attach(wm,get_instructions(ui.catalog[ui.selected].key))
                ui.status = "已放入对话输入框，等待发送"
            elif action == "SAVE":
                raw = wm.mr_chat.reply.strip()
                if raw.startswith("```") and raw.endswith("```"):
                    raw = raw.split("\n",1)[1].rsplit("```",1)[0]
                content.save(root,json.loads(raw))
                sync(ui,root)
                ui.status = "已保存至项目内容库"
            elif action in {"INSERT","PREVIEW"}:
                key = ui.items[ui.item].key
                text = content.instructions(root, key, ui.stage-1)
                if action == "INSERT":
                    _attach(wm, text)
                    ui.status = "已放入对话输入框，等待发送"
                else:
                    wm.clipboard = json.dumps(content.read(root,key),ensure_ascii=False,indent=2)
                    ui.status = "已复制内容定义"
            else:
                raise ValueError("未知操作")
            return {"FINISHED"}
        except Exception as exc:
            ui.status = str(exc)[:240]
            self.report({"WARNING"}, ui.status)
            return {"CANCELLED"}


def _button(row, action, text, index=0):
    op = row.operator("mrelay.skills", text=text)
    op.action, op.index = action, index



def _clean(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!??\[([^\]]+)\]\([^)]*\)",r"\1",text)
    for raw in text.splitlines():
        line=raw.strip()
        if not line or line.startswith(("```","~~~")) or re.fullmatch(r"[ |:\-=]+",line):
            continue
        line=re.sub(r"^#{1,6}\s+|^>\s*", "", line)
        line=re.sub(r"^[-*+]\s+", "• ", line)
        line=re.sub(r"(?<!\w)([*_]{1,2})(.+?)\1(?!\w)",r"\2",line)
        line=line.replace("`","").replace("**","").strip("| ")
        yield line


def _wrap(text, width):
    """Wrap CJK a glyph at a time, keeping ordinary Latin words together."""
    for paragraph in _clean(text):
        line=""
        used=0
        for word in re.findall(r"[A-Za-z0-9_./-]+|.", paragraph):
            cells=sum(2 if unicodedata.east_asian_width(c) in ("W","F") else 1 for c in word)
            if line and used+cells>width and word not in "，、。；：？！）」】":
                yield line.rstrip()
                line=""
                used=0
            if not line and word.isspace():
                continue
            while cells>width:
                yield word[:width]
                word=word[width:]
                cells=len(word)
            line+=word
            used+=cells
        if line.strip():
            yield line.rstrip()


def _fold(layout, ui, attr, title):
    opened=getattr(ui,attr)
    layout.prop(ui,attr,text=title,emboss=False,icon="TRIA_DOWN" if opened else "TRIA_RIGHT")
    return opened


def _labels(layout, text, width):
    col=layout.column(align=True)
    for line in _wrap(text,width):
        col.label(text=line,translate=False)


_REF_LABELS={
    "addon-architecture":"插件结构", "api-pitfalls":"接口注意事项",
    "verification":"验证流程", "blender-ui":"Blender 界面",
    "pbr-guide":"物理材质", "studio-guide":"棚拍指南",
    "diagnostic-playbook":"渲染诊断", "checklist":"检查清单", "baking-guide":"烘焙指南",
}


def _reader(layout,ui,width):
    key=ui.catalog[ui.selected].key
    refs=references(key)
    if refs and _fold(layout,ui,"show_refs",f"参考资料（{len(refs)}）"):
        col=layout.column(align=True)
        _button(col,"READ","技能正文")
        for i,ref in enumerate(refs,1):
            name=ref.split("/")[-1].rsplit(".",1)[0]
            _button(col,"READ",_REF_LABELS.get(name,name),i)
    title="技能全文"
    if 0 < ui.reference <= len(refs):
        label=refs[ui.reference-1].split("/")[-1].rsplit(".",1)[0]
        title=_REF_LABELS.get(label,label)
    if not _fold(layout,ui,"full",title):
        return
    text,_,_=_read(ui)
    lines=list(_wrap(text,width))
    pages=max(1,(len(lines)+9)//10)
    current=min(ui.page,pages)
    box=layout.box()
    if ui.reference:
        _button(box,"READ","返回技能正文")
    col=box.column(align=True)
    for line in lines[(current-1)*10:current*10]:
        col.label(text=line,translate=False)
    if pages>1:
        row=box.row(align=True)
        prev=row.row(align=True)
        prev.enabled=current>1
        _button(prev,"PAGE","上一页",current-1)
        row.label(text=f"{current} / {pages}")
        nxt=row.row(align=True)
        nxt.enabled=current<pages
        _button(nxt,"PAGE","下一页",current+1)
    _button(box,"COPY","复制全文")


class MR_PT_skills(bpy.types.Panel):
    """Draw helper embedded in the main MRelay panel, never registered separately."""
    bl_label = "技能"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "MRelay"

    def draw(self, context):
        ui=context.window_manager.mrelay_skills
        layout=self.layout
        scale=max(.5,context.preferences.system.ui_scale)
        width=max(12,int((context.region.width/scale-64)/7.7))
        row=layout.row(align=True)
        row.prop(ui,"query",text="",placeholder="搜索技能名称或英文 ID",icon="VIEWZOOM")
        row.operator("mrelay.skills",text="",icon="FILE_REFRESH").action="RELOAD"
        if ui.status and (not ui.status.startswith("已载入") or "无效" in ui.status):
            _labels(layout,ui.status,width)
            if ui.last_file:
                from pathlib import Path
                layout.operator("wm.path_open", text="打开结果目录", icon="FILE_FOLDER").filepath=str(Path(ui.last_file).parent)
        if not ui.catalog:
            _button(layout,"RELOAD","重载 Agent、Skills 与 MCP")
        elif not any(_matches(item,ui.query) for item in ui.catalog):
            layout.label(text="未找到匹配技能")
        else:
            layout.template_list("MR_UL_skills","skills",ui,"catalog",ui,"selected",
                                 item_dyntip_propname="key",rows=5,maxrows=7,sort_lock=True)
            if ui.selected<len(ui.catalog):
                _labels(layout,ui.catalog[ui.selected].detail,width)
                key=ui.catalog[ui.selected].key
                if actions.available(key):
                    row=layout.row()
                    row.operator_context="INVOKE_DEFAULT"
                    row.operator("mrelay.skill_action",text=actions.label(key),icon="PLAY").key=key
                row=layout.row(align=True)
                _button(row,"PLAN","用于规划")
                _button(row,"USE","填入对话")
                try:
                    _reader(layout,ui,width)
                except (IndexError,KeyError,OSError,ValueError):
                    layout.label(text="技能已变更，请重载")
        if _fold(layout,ui,"library","协作内容库"):
            box=layout.box()
            _button(box,"SAVE","保存当前回复中的 JSON")
            if ui.items:
                box.template_list("UI_UL_list","agent_content",ui,"items",ui,"item",rows=3)
                if ui.item<len(ui.items) and int(ui.items[ui.item].detail):
                    box.prop(ui,"stage",text="序号 1–"+ui.items[ui.item].detail)
                row=box.row(align=True)
                _button(row,"PREVIEW","复制定义")
                _button(row,"INSERT","填入对话")


_CLASSES=(MRSkillRow,MRSkills,MR_UL_skills,MR_OT_skills)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mrelay_skills = PointerProperty(type=MRSkills,options={"SKIP_SAVE"})
    if getattr(bpy.context,"window_manager",None):
        sync(bpy.context.window_manager.mrelay_skills)


def unregister():
    del bpy.types.WindowManager.mrelay_skills
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
