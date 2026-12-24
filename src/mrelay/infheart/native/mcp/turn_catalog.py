# SPDX-License-Identifier: GPL-3.0-only
"""Per-turn schema selection. The Studio router still owns permissions and execution."""
import json
import re

FIND = "mrelay_find_tools"
GROUPS = {
    "production": ("制作计划|制作方案|生产计划|production plan", "mrelay_production mrelay_rust verify_scene_contract"),
    "scene": ("场景|选区|选中|物体|对象|scene|object|select", "get_objects_summary get_object_detail_summary search_scene_entities get_scene_settings mrelay_rust"),
    "edit": ("移动|旋转|缩放|删除|改名|变换|修改|transform|move|rotate|resize|rename|delete", "mrelay_rust preview_scene_changes apply_scene_changes verify_scene_contract"),
    "rust": ("rust|批量|帧|动画|材质|灯光|相机|镜头|uv|frame|animat|material|camera|light|batch", "mrelay_rust get_scene_settings verify_scene_contract"),
    "review": ("对图|轮廓|reference_review|复核|验收|截图|视图|检查|review|verify|check|viewport|screenshot", "mrelay_model_step verify_scene_contract mrelay_pipeline_gate mrelay_rust get_clean_view3d_as_image"),
    "build": ("建模|参考图|三视图|白模|reference_blockout|reference_character|网格|拓扑|三角面|蒙皮|mesh-workflow|pipeline_gate|搭建|几何|建造|造型|forma|mesh|modeling|build", "skill_search skill_load mrelay_model_step mrelay_pipeline_gate prepare_forma_model apply_forma_model build_in_background_blender create_scene_from_reference place_build_placeholder verify_scene_contract"),
    "generate": ("生成|图生|文生|生图|视频|generate|video|image|3d", "list_generation_models generate_image generate_video generate_model create_3d_assets get_generation_task import_generated_model"),
    "skills": ("技能|skill|工作流|workflow", "skill_search skill_load skill_read_resource"),
    "files": ("文件|目录|路径|file|folder|directory|path", "list_directory glob_files grep_files read_file write_file edit_file"),
    "web": ("联网|网页|上网|网址|搜索引擎|web|https?://|online search", "web_search web_fetch"),
    "navigate": ("跳转|切换工作区|定位对象|jump to|navigate", "jump_to_tab_by_name jump_to_tab_by_space_type jump_to_view3d_object_by_name jump_to_view3d_object_data_by_name point_to"),
    "render": ("缩略图|渲染|render|thumbnail", "render_thumbnail_to_path render_viewport_to_path get_scene_settings"),
    "blend": ("丢失|缺失|外链|数据块|blendfile|missing files|datablock", "get_blendfile_summary_datablocks get_blendfile_summary_missing_files get_blendfile_summary_of_linked_libraries get_blendfile_summary_path_info get_blendfile_summary_usage_guess"),
    "settings": ("场景设置|分辨率|帧率|scene settings|resolution|fps", "get_scene_settings edit_scene_settings edit_scene_data"),
    "interface": ("窗口截图|界面截图|window screenshot|area screenshot", "get_screenshot_of_window_as_json get_screenshot_of_window_as_image get_screenshot_of_area_as_image"),
    "content": ("安装技能|创建技能|创建角色|创建工作流|install skill|create skill", "preview_agent_content install_agent_content"),
    "memory": ("记住|记忆|remember|memory", "propose_memory"),
    "notify": ("通知|notify|notification", "send_notification"),
    "team": ("组队|团队|协作|多人|子代理|team|subagent|delegate", "spawn_subagent list_subagents send_subagent wait_subagents cancel_subagent todo_write"),
    "code": ("脚本|编程|代码|python|script|code|命令行", "run_python run_command list_addons reload_addon read_file edit_file"),
    "attachments": ("附件|参考图|上传|attachment|reference", "inspect_attachment read_attachment list_attachment search_attachment inspect_local_images verify_image_crop"),
}
DISCOVERY = {"type": "function", "function": {
    "name": FIND,
    "description": "Reveal additional available tool schemas for this turn by name, keyword or group: "
                   + ", ".join(GROUPS) + ". Does not run tools. Use skills to search local Skills.",
    "parameters": {"type": "object", "properties": {"query": {"type": "string"}},
                   "required": ["query"], "additionalProperties": False},
}}


def matches(text):
    return {name for name, (pattern, _) in GROUPS.items() if re.search(pattern, text.casefold())}


def members(groups):
    return {tool for group in groups for tool in GROUPS[group][1].split()}


def select(text):
    groups = matches(text)
    if {"production", "review", "scene"} <= groups and "rust" in text.casefold():
        # The plan already captures the selection and runs Rust. Avoid prompting
        # a separate scene read, screenshot or modeling route for a review.
        groups -= {"scene", "review"}
        if re.search(r"不建模|无需建模|no modeling", text.casefold()):
            groups.discard("build")
        if re.search(r"不用脚本|无需脚本|no scripts", text.casefold()):
            groups.discard("code")
    explicit = set(re.findall(r"[a-z][a-z0-9]*_[a-z0-9_]+", text.casefold()))
    return members(groups) | explicit | {"question", "read_tool_result", "skill_search", "skill_load"}


def reveal(query, available):
    query = query.strip().casefold()
    if not query:
        return []
    if query in GROUPS:
        return sorted(members({query}) & available.keys())
    if query in available:
        return [query]
    tokens = query.split()
    ranked = []
    for name, tool in available.items():
        haystack = (name + " " + tool.get("description", "")).casefold()
        if all(token in haystack for token in tokens):
            ranked.append((query not in name, name))
    return [name for _, name in sorted(ranked)[:8]] or sorted(members(matches(query)) & available.keys())[:8]


class TurnCatalog:
    def __init__(self):
        self.extra = set()
        self.available = {}

    @staticmethod
    def denied(session, registry):
        from ..skills.compat import tool_list
        with session.transcript.lock:
            active = {item.get("content_hash") for item in session.active_skills}
        if not active:
            return set()
        return {name for skill in registry.definitions(include_disabled=True)
                if skill.content_hash in active
                for name in tool_list(skill.extra_fields.get("disallowed-tools", ""))}

    @classmethod
    def offered(cls, tools, session, registry, scoped):
        """Apply the same restrictions to direct, shared and turn-based routes."""
        denied = cls.denied(session, registry)
        result = [t for t in tools if t["function"]["name"] not in denied
                  and t["function"]["name"] != FIND]
        if result and not scoped and session.interaction_mode == "agent" and FIND not in denied:
            result.append(DISCOVERY)
        return result

    @staticmethod
    def lookup(tools, raw):
        """Static MCP clients cannot rely on a subsequent schema refresh."""
        available = {t["function"]["name"]: t["function"] for t in tools}
        if FIND not in available:
            raise ValueError("Tool search unavailable in this session")
        del available[FIND]
        names = reveal(TurnCatalog.query(raw), available)
        return json.dumps({"tools": [available[name] for name in names]}, ensure_ascii=False)

    @staticmethod
    def query(raw):
        args = json.loads(raw)
        if not isinstance(args, dict) or not isinstance(args.get("query"), str):
            raise ValueError("Expected a tool group or search query")
        return args["query"][:160]

    def discover(self, raw):
        names = reveal(self.query(raw), self.available)
        self.extra.update(names)
        return json.dumps({"available_next_round": names})

    def schemas(self, tools, session, registry, pending):
        from ...src.studio.agent.messages import is_conversation_user_message, message_leading_text
        self.available = {}
        if session.kind not in {"chat", "subagent"} or session.interaction_mode != "agent":
            return tools
        if not any(t["function"]["name"] == FIND for t in tools):
            return tools
        tools = [t for t in tools if t["function"]["name"] != FIND]
        with session.transcript.lock:
            user = next((m for m in reversed(session.api_messages) if is_conversation_user_message(m)), None)
            text = message_leading_text(user) if user else ""
            active = {item.get("content_hash") for item in session.active_skills}
        wanted = select(text)
        if user and isinstance(user.get("content"), list):
            wanted.update(members({"attachments"}))
        if "skill_load" in self.extra:
            wanted.add("skill_read_resource")
        if pending:
            wanted.update(members({"team"}))
        if active:
            wanted.update(members({"skills"}))
            for skill in registry.definitions():
                if skill.content_hash in active:
                    wanted.update(skill.allowed_tools or ())
        return self.filter(tools, wanted)

    def filter(self, tools, wanted):
        available = {t["function"]["name"]: t["function"] for t in tools}
        self.available = available
        if len(available) <= 10:
            return tools + [DISCOVERY]
        visible = []
        for tool in tools:
            fn = tool["function"]
            name = fn["name"]
            if name not in wanted and name not in self.extra:
                continue
            if name == "skill_search":
                fn = dict(fn, description="Search enabled local Skill names and descriptions for this task. Then use skill_load.")
            elif name == "skill_load":
                fn = dict(fn, description="Load one exact Skill identifier returned by skill_search. No permission changes.")
            visible.append(dict(tool, function=fn))
        return visible + [DISCOVERY]
