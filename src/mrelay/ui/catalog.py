"""Every operation the panels draw, grouped by the panel that draws it. Labels are the UI's own wording.

Module of each id: project/scene/sheet/geometry M1, shots/lookdev/interaction M2, lighting #15,
plan/conversation/skills/scheduling/mcp M3 (contract in docs/设计规范.md), generation M4, delivery M5.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Entry:
    key: str
    label: str
    icon: str
    props: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def id(self) -> str:
        return self.key.split("#", 1)[0]


def _e(key, label, icon, **props):
    return Entry(key, label, icon, props)


SECTIONS: dict[str, tuple[Entry, ...]] = {
    "project": (_e("project.set_root", "设置项目目录", "FILE_FOLDER"),),
    "scene": (
        _e("scene.new", "新建场景", "ADD"),
        _e("scene.duplicate", "复制为独立副本", "DUPLICATE"),
        _e("scene.rename", "重命名场景", "GREASEPENCIL"),
        _e("scene.link_origin", "设置来源场景", "LINKED"),
        _e("scene.switch", "返回来源场景", "BACK"),
        _e("scene.link_selected", "链接所选物体到场景", "LINKED"),
        _e("scene.open_map", "打开空间地图", "NODETREE"),
        _e("scene.sync_map", "刷新空间地图", "FILE_REFRESH"),
    ),
    "assets": (
        _e("project.ingest_inbox", "收取文件", "IMPORT"),
        _e("project.import_file", "导入文件", "FILEBROWSER"),
        _e("project.snapshot#glb", "保存所选网格", "EXPORT", mode="EXPORT_GLB"),
        _e("project.snapshot#render", "渲染当前相机", "RENDER_STILL", mode="RENDER"),
        _e("project.import_result", "导入当前场景", "IMPORT"),
        _e("project.import_result#separate", "在新场景打开", "SCENE_DATA", separate=True),
    ),
    "board": (
        _e("sheet.new", "新建画板场景", "IMAGE_REFERENCE"),
        _e("sheet.add_image", "添加到当前画板", "ADD"),
        _e("sheet.arrange", "排列画板", "SNAP_GRID"),
    ),
    "model": (
        _e("geometry.add_primitive", "添加基础几何", "MESH_CUBE"),
        _e("geometry.add_modifier#mirror", "镜像", "MOD_MIRROR", kind="MIRROR"),
        _e("geometry.add_modifier#bevel", "倒角", "MOD_BEVEL", kind="BEVEL"),
        _e("geometry.add_modifier#solidify", "实体化", "MOD_SOLIDIFY", kind="SOLIDIFY"),
        _e("geometry.add_modifier#array", "线性阵列", "MOD_ARRAY", kind="ARRAY"),
        _e("geometry.add_modifier#boolean", "添加布尔", "MOD_BOOLEAN", kind="BOOLEAN"),
    ),
    "viewport": (
        _e("geometry.place_on_surface", "贴附到表面", "SNAP_FACE"),
        _e("geometry.align_view#Align_Left_Up", "左上", "NONE", mode="Align_Left_Up"),
        _e("geometry.align_view#Align_Up", "上", "NONE", mode="Align_Up"),
        _e("geometry.align_view#Align_Right_Up", "右上", "NONE", mode="Align_Right_Up"),
        _e("geometry.align_view#Align_Left", "左", "NONE", mode="Align_Left"),
        _e("geometry.align_view#Align_Center", "居中", "NONE", mode="Align_Center"),
        _e("geometry.align_view#Align_Right", "右", "NONE", mode="Align_Right"),
        _e("geometry.align_view#Align_Left_Down", "左下", "NONE", mode="Align_Left_Down"),
        _e("geometry.align_view#Align_Down", "下", "NONE", mode="Align_Down"),
        _e("geometry.align_view#Align_Right_Down", "右下", "NONE", mode="Align_Right_Down"),
        _e("geometry.center_view#horizontal", "水平居中", "CENTER_ONLY", horizontal=True),
        _e("geometry.center_view#vertical", "竖直居中", "CENTER_ONLY", horizontal=False),
        _e("geometry.distribute_view#horizontal", "水平分布", "ALIGN_JUSTIFY", horizontal=True),
        _e("geometry.distribute_view#vertical", "竖直分布", "ALIGN_JUSTIFY", horizontal=False),
        _e("geometry.align#align", "包围盒对齐", "ALIGN_CENTER", mode="ALIGN"),
        _e("geometry.align#distribute", "等距分布", "ALIGN_JUSTIFY", mode="DISTRIBUTION"),
        _e("geometry.align#world", "对齐到世界原点", "WORLD", mode="ORIGINAL"),
        _e("geometry.align#active", "对齐到活动物体", "PIVOT_ACTIVE", mode="ACTIVE"),
        _e("geometry.align#cursor", "对齐到游标", "PIVOT_CURSOR", mode="CURSOR"),
        _e("geometry.pack#row", "水平紧凑排布", "SNAP_EDGE", mode="ROW"),
        _e("geometry.pack#column", "竖直紧凑排布", "SNAP_EDGE", mode="COLUMN"),
        _e("geometry.pack#grid", "网格紧凑排布", "SNAP_GRID", mode="GRID"),
        _e("geometry.match_size#length", "按长度匹配尺寸", "FULLSCREEN_ENTER", axis="LENGTH"),
        _e("geometry.match_size#width", "按宽度匹配尺寸", "FULLSCREEN_ENTER", axis="WIDTH"),
        _e("geometry.match_size#overall", "同尺寸匹配", "FULLSCREEN_ENTER", axis="OVERALL"),
        _e("geometry.group", "打组", "GROUP"),
        _e("geometry.ungroup", "解组", "X"),
        _e("geometry.group_exit", "退出组", "BACK"),
        _e("geometry.lock#lock", "锁定选中", "LOCKED", action="LOCK"),
        _e("geometry.lock#unlock", "解锁", "UNLOCKED", action="UNLOCK"),
        _e("geometry.lock#unlock_all", "全部解锁", "UNLOCKED", action="UNLOCK_ALL"),
        _e("geometry.scatter_apply", "应用散布", "CHECKMARK"),
        _e("geometry.scatter_clear", "清除散布", "TRASH"),
        _e("geometry.scatter_weights", "随机权重", "SORTBYEXT"),
        _e("geometry.add_whiteboard#21_9", "21:9", "MESH_PLANE", preset="21_9"),
        _e("geometry.add_whiteboard#16_9", "16:9", "MESH_PLANE", preset="16_9"),
        _e("geometry.add_whiteboard#9_16", "9:16", "MESH_PLANE", preset="9_16"),
        _e("geometry.add_whiteboard#4_3", "4:3", "MESH_PLANE", preset="4_3"),
        _e("geometry.add_whiteboard#3_4", "3:4", "MESH_PLANE", preset="3_4"),
        _e("geometry.add_whiteboard#1_1", "1:1", "MESH_PLANE", preset="1_1"),
    ),
    "shots": (
        _e("shots.create_shot#static", "定机", "CAMERA_DATA", mode="static"),
        _e("shots.create_shot#orbit", "环绕", "CON_FOLLOWPATH", mode="orbit"),
        _e("shots.create_shot#dolly", "推拉", "CON_FOLLOWPATH", mode="dolly"),
        _e("shots.create_shot#truck", "横移", "CON_FOLLOWPATH", mode="truck"),
        _e("shots.preview_range", "设置镜头区间", "PREVIEW_RANGE"),
        _e("shots.cut", "在当前帧切镜", "MARKER_HLT"),
        _e("shots.activate_camera", "切换相机", "VIEW_CAMERA"),
    ),
    "lighting": (
        _e("lighting.three_point", "三点布光", "LIGHT"),
        _e("lighting.add_light#point", "点光", "LIGHT_POINT", type="POINT"),
        _e("lighting.add_light#sun", "平行光", "LIGHT_SUN", type="SUN"),
        _e("lighting.add_light#spot", "聚光", "LIGHT_SPOT", type="SPOT"),
        _e("lighting.add_light#area", "面光", "LIGHT_AREA", type="AREA"),
        _e("lighting.set_world_strength", "环境亮度", "WORLD"),
    ),
    "media": (
        _e("shots.still", "相机出图", "RENDER_STILL"),
        _e("shots.render_mp4", "输出短片", "RENDER_ANIMATION"),
        _e("lookdev.grade_image", "处理图像", "IMAGE_DATA"),
        _e("lookdev.relief_mesh", "生成浮雕网格", "MESH_GRID"),
        _e("lookdev.replace_region", "局部替换", "MOD_MASK"),
        _e("generation.list_models", "读取本机模型列表", "FILE_REFRESH"),
        _e("generation.image", "文生图", "IMAGE_DATA"),
        _e("generation.inpaint", "局部重绘", "BRUSH_DATA"),
        _e("generation.image_to_video", "图生视频", "FILE_MOVIE"),
        _e("generation.image_to_glb", "图片转模型", "MESH_ICOSPHERE"),
        _e("generation.custom", "运行自定义工作流", "NODETREE"),
        _e("generation.fetch", "查询并入库", "IMPORT"),
        _e("generation.cloud_preview", "预览云端发送内容", "WORLD"),
        _e("generation.cloud_send", "确认并发送", "CHECKMARK"),
        _e("generation.cloud_fetch", "查询云端任务", "IMPORT"),
    ),
    "texture": (
        _e("lookdev.make_texture#tile", "导出无缝底色", "TEXTURE", kind="tile"),
        _e("lookdev.make_texture#pbr", "导出 PBR 贴图", "MATERIAL", kind="pbr"),
        _e("lookdev.make_environment", "修缝并设为世界环境", "WORLD", apply_world=True),
    ),
    "services": (
        _e("generation.check_services", "检查本机服务", "FILE_REFRESH"),
        _e("generation.test_connection", "测试远程连接", "LINKED"),
    ),
    "delivery": (
        _e("delivery.usd_export#selection", "导出所选", "EXPORT", selection=True),
        _e("delivery.usd_export#all", "导出全场景", "EXPORT", selection=False),
        _e("delivery.usd_import", "导入 USD 到新场景", "IMPORT"),
        _e("delivery.usd_describe", "检查 USD", "VIEWZOOM"),
        _e("delivery.usd_compose", "创建镜头层", "LINK_BLEND"),
        _e("delivery.usd_variant", "切换变体", "FILE_REFRESH"),
        _e("delivery.psd_export", "导出分层 PSD", "IMAGE_RGB_ALPHA"),
        _e("delivery.exr_export", "导出多通道 EXR", "RENDERLAYERS"),
        _e("delivery.exchange_export#ue", "导出到 UE", "EXPORT", target="UE"),
        _e("delivery.exchange_export#maya", "导出到 Maya", "EXPORT", target="Maya"),
        _e("delivery.exchange_export#houdini", "导出到 Houdini", "EXPORT", target="Houdini"),
        _e("delivery.exchange_export#live2d", "导出到 Live2D", "EXPORT", target="Live2D"),
    ),
    "plan": (
        _e("plan.draft", "生成计划", "PRESET"),
        _e("plan.approve", "批准并开始", "CHECKMARK"),
        _e("plan.revise", "提交修改", "GREASEPENCIL"),
        _e("plan.reject", "放弃计划", "X"),
        _e("plan.run_next", "执行下一步", "PLAY"),
        _e("plan.pause", "暂停", "PAUSE"),
        _e("plan.resume", "继续", "PLAY"),
        _e("plan.takeover", "接管", "HAND"),
        _e("plan.replay", "回放演示", "LOOP_BACK"),
        _e("plan.export_markdown", "计划存为 Markdown", "EXPORT"),
    ),
    "memory": (
        _e("memory.add", "新增记忆", "ADD"),
        _e("memory.edit", "编辑记忆", "GREASEPENCIL"),
        _e("memory.delete", "删除记忆", "TRASH"),
        _e("memory.approve", "批准记忆", "CHECKMARK"),
        _e("memory.reject", "拒绝候选", "X"),
        _e("memory.export", "导出记忆", "EXPORT"),
    ),
    "approvals": (
        _e("approval.approve", "批准并执行", "CHECKMARK"),
        _e("approval.reject", "拒绝", "X"),
    ),
    "question": (
        _e("question.answer", "回答提问", "CHECKMARK"),
        _e("question.skip", "跳过提问", "CANCEL"),
    ),
    "chat": (
        _e("conversation.new", "新建会话", "ADD"),
        _e("conversation.send", "发送消息", "PLAY"),
        _e("conversation.cancel", "取消提问", "CANCEL"),
        _e("conversation.withdraw", "撤回排队消息", "BACK"),
        _e("conversation.attach", "添加附件", "FILEBROWSER"),
        _e("conversation.detach", "移除附件", "X"),
        _e("conversation.regenerate", "重新生成", "FILE_REFRESH"),
        _e("conversation.edit_resend", "编辑并重发", "GREASEPENCIL"),
        _e("conversation.delete_turn", "删除此条", "TRASH"),
        _e("conversation.search", "搜索会话", "VIEWZOOM"),
        _e("conversation.resume", "恢复会话", "RECOVER_LAST"),
        _e("conversation.rename", "重命名会话", "GREASEPENCIL"),
        _e("conversation.pin#on", "置顶", "PINNED", pinned=True),
        _e("conversation.pin#off", "取消置顶", "PINNED", pinned=False),
        _e("conversation.archive#on", "归档", "PACKAGE", archived=True),
        _e("conversation.archive#off", "取消归档", "PACKAGE", archived=False),
        _e("conversation.delete", "删除会话", "TRASH"),
        _e("conversation.set_reply", "回复设置", "PREFERENCES"),
        _e("conversation.save_input", "保存草稿", "DOCUMENTS"),
        _e("conversation.draft", "整理需求", "TEXT"),
        _e("conversation.to_plan", "转到规划", "FORWARD"),
    ),
    "skills": (
        _e("skills.reload", "重载技能", "FILE_REFRESH"),
        _e("skills.run", "运行技能", "PLAY"),
        _e("skills.use_for_plan", "用于规划", "PRESET"),
        _e("skills.fill_chat", "填入对话", "TEXT"),
        _e("skills.export_claude", "导出到 .claude/skills", "EXPORT"),
    ),
    "cards": (
        _e("cards.save", "新建卡牌", "ADD"),
        _e("cards.send", "发送给 Agent", "PLAY"),
        _e("cards.remove", "移除卡牌", "TRASH"),
    ),
    "instructions": (_e("agent.instructions_open", "创建说明文件", "TEXT"),),
    "schedule": (
        _e("scheduling.add", "添加定时规划", "ADD"),
        _e("scheduling.toggle", "启用或暂停调度", "TIME"),
        _e("scheduling.run_now", "立即运行", "PLAY"),
        _e("scheduling.remove", "移除定时规划", "REMOVE"),
    ),
    "mcp": (
        _e("mcp.export_report", "导出场景报告", "EXPORT"),
        _e("mcp.read_proposal", "读取待审提案", "IMPORT"),
        _e("mcp.apply_proposal", "审核并应用提案", "CHECKMARK"),
    ),
    "notify": (_e("notify.clear", "清空通知", "TRASH"),),
    "access": (
        _e("mcp.start", "启动 MCP 服务", "PLAY"),
        _e("mcp.stop", "停止 MCP 服务", "PAUSE"),
    ),
    "sandbox": (
        _e("sandbox.open", "打开沙盒", "SCENE_DATA"),
        _e("sandbox.merge", "合并沙盒", "AUTOMERGE_ON"),
        _e("sandbox.discard", "丢弃沙盒", "TRASH"),
        _e("checkpoint.create", "创建检查点", "KEYFRAME_HLT"),
        _e("checkpoint.restore", "恢复检查点", "LOOP_BACK"),
    ),
    "demo": (
        _e("interaction.set_recording#on", "录制选区变化", "REC", enabled=True),
        _e("interaction.set_recording#off", "结束录制", "SNAP_FACE", enabled=False),
        _e("interaction.narrate#on", "开启解说", "TEXT", enabled=True),
        _e("interaction.narrate#off", "关闭解说", "CANCEL", enabled=False),
        _e("interaction.snapshot_selection", "追加当前选区", "RESTRICT_SELECT_OFF"),
        _e("interaction.cue_object", "标注物体", "PINNED"),
        _e("interaction.cue_point", "标注空间位置", "EMPTY_AXIS"),
        _e("interaction.drop_in", "模型落地", "IMPORT"),
        _e("interaction.play", "回放指针", "PLAY"),
        _e("interaction.pause", "暂停", "PAUSE"),
        _e("interaction.resume", "继续", "PLAY"),
        _e("interaction.stop", "停止", "CANCEL"),
        _e("interaction.step#previous", "上一步", "TRIA_LEFT", direction="previous"),
        _e("interaction.step#next", "下一步", "TRIA_RIGHT", direction="next"),
        _e("interaction.clear_steps", "清空演示", "TRASH"),
    ),
}

# Parameters the panels fill in at draw time from the scene, a list selection or the runs log.
PASSED: dict[str, tuple[str, ...]] = {
    "project.import_result": ("job",),
    "scene.switch": ("scene",),
    "shots.preview_range": ("camera",),
    "shots.cut": ("camera",),
    "shots.activate_camera": ("camera",),
    "generation.fetch": ("task",),
    "generation.cloud_fetch": ("task",),
    "generation.cloud_send": ("kind", "region", "prompt", "source", "host", "path", "sha256"),
    "interaction.cue_object": ("object",),
    "geometry.lock": ("names",),
    "cards.send": ("card",),
    "cards.remove": ("card",),
    "memory.edit": ("entry",),
    "memory.delete": ("entry",),
    "memory.approve": ("entry",),
    "memory.reject": ("entry",),
    "approval.approve": ("ref",),
    "approval.reject": ("ref",),
    "conversation.regenerate": ("index",),
    "conversation.edit_resend": ("index",),
    "conversation.delete_turn": ("index",),
    **{
        f"plan.{name}": ("plan_id",)
        for name in (
            "approve",
            "revise",
            "reject",
            "run_next",
            "pause",
            "resume",
            "takeover",
            "replay",
            "export_markdown",
        )
    },
}

ENTRIES: dict[str, Entry] = {e.key: e for entries in SECTIONS.values() for e in entries}
EXPECTED: frozenset[str] = frozenset(e.id for e in ENTRIES.values())
MODULE_OF_PREFIX = {
    "project": "project",
    "scene": "scene",
    "sheet": "scene",
    "geometry": "geometry",
    "shots": "shots",
    "lighting": "lighting",
    "lookdev": "lookdev",
    "interaction": "interaction",
    "generation": "generation",
    "delivery": "delivery",
    "plan": "agent",
    "question": "agent",
    "approval": "agent",
    "memory": "memory",
    "conversation": "conversation",
    "skills": "agent",
    "scheduling": "scheduling",
    "mcp": "agent",
    "agent": "agent",
    "cards": "agent",
    "sandbox": "agent",
    "checkpoint": "agent",
    "acp": "agent",
    "notify": "notify",
}

# Operators the UI draws that are not registry operations: view refresh, placeholder, Blender's own.
UI_LOCAL = frozenset(
    {
        "mrelay.logs_refresh",
        "mrelay.unavailable",
        "mrelay.copy_client_config",
        "mrelay.arrange",
        "mrelay.tool_group_rename",
    }
)
NATIVE = frozenset({"wm.path_open", "wm.tool_set_by_id"})

# Registered by a module but deliberately not drawn: covered by native UI, or not a README feature.
NOT_DRAWN = frozenset(
    {
        "project.list_jobs",
        "scene.list",
        "scene.save_card",
        "scene.remove_card",
        "scene.set_camera",
        "scene.capture_view",
        "geometry.layout",
        "geometry.scatter",
        "geometry.move",
        "geometry.rotate",
        "geometry.scale",
        "geometry.stretch",
        "geometry.set_place_axis",
        "geometry.scatter_stamp",
        "geometry.scatter_erase",
        "geometry.scatter_replace",
        "geometry.group_rename",
        "geometry.clear_mesh",
        "shots.set_lens",
        "shots.set_dof",
        "shots.jump_to_frame",
        "lighting.list",
        "interaction.pin_at_pointer",
        "interaction.jump_to_step",
        "interaction.focus_step",
        "interaction.remove_step",
        "plan.propose",
        "question.ask",
        "memory.propose",
        "agent.instructions_save",
        "generation.model_info",
        "acp.presets",
        "acp.probe",
        "notify.send",
    }
)


def entry(key: str) -> Entry:
    return ENTRIES[key]
