# SPDX-License-Identifier: GPL-3.0-only
"""Small, version-checked edits for the separately installed Studio UI."""


def changes(src):
    files = {}

    def edit(path, before, after):
        path = src / path
        body = files.get(path, path.read_bytes())
        nl = b"\r\n" if b"\r\n" in body else b"\n"
        old, new = (s.encode().replace(b"\n", nl) for s in (before, after))
        if new in body:
            return
        if body.count(old) != 1:
            raise ValueError(f"Studio version mismatch: {path.name} {before[:60]}")
        files[path] = body.replace(old, new)

    field = '    mrelay_full_motion_v1: bpy.props.BoolProperty(default=False, options={"HIDDEN"})'
    prefs = "preferences/__init__.py"
    anchor = "    ui_effects_profile: bpy.props.EnumProperty("
    if field.encode() not in (src / prefs).read_bytes():
        edit(prefs, anchor, field + "\n" + anchor)
    edit(prefs, field, field + '''
    mr_show_chat: bpy.props.BoolProperty(name="左侧工作台", default=True)
    mr_show_input: bpy.props.BoolProperty(name="底部输入栏", default=True)
    mr_show_hint: bpy.props.BoolProperty(name="空白对话提示", default=False)
    mr_assets_first: bpy.props.BoolProperty(name="启动时优先显示资源", default=True)''')
    service = "studio/agent/runtime/service.py"
    edit(service, "        self.tools = AgentToolRouter(",
         """        from .....native.mcp.studio_tools import StudioTools
        studio_tools = StudioTools(self.config.blender_tools_enabled, coding_approval)
        self.tools = AgentToolRouter(""")
    edit(service, "(self.build_placeholders, self.background_builds, self.scene_build)",
         "(self.build_placeholders, self.background_builds, self.scene_build, studio_tools)")
    header = "ui/internal_header.py"
    anchor = '            control(layout, "focus", "FULLSCREEN_ENTER", "场景专注", app.scene_mode)'
    if b'mr_show_chat' not in (src / header).read_bytes():
        edit(header, anchor, '''            pref = context.preferences.addons["MRelayStudio"].preferences
            for key in ("mr_show_chat", "mr_show_input", "mr_show_hint", "mr_assets_first"):
                layout.prop(pref, key)
            layout.separator()
''' + anchor)
    settings = '                layout.prop(pref, key)'
    edit(header, settings, settings + '\n            layout.operator("mrelay.restore_studio", icon="FILE_REFRESH")')
    anchor = '        control(row, "focus", "FULLSCREEN_ENTER", selected=app.scene_mode)'
    edit(header, anchor, '''        pref = context.preferences.addons["MRelayStudio"].preferences
        row.prop(pref, "mr_show_chat", text="", icon="WINDOW", toggle=True)
        row.prop(pref, "mr_show_input", text="", icon="KEYINGSET", toggle=True)
''' + anchor)
    edit("studio/panels/studio_shell.py",
         "        if self.app.scene_mode and not self.app._local_reference_composer_only:",
         "        if (self.app.scene_mode or not get_pref().mr_show_chat) and not self.app._local_reference_composer_only:")
    edit("studio/panels/history_panel.py", '        self._content_view = "history"',
         '        self._content_view = "assets" if get_pref().mr_assets_first else "history"')
    edit("studio/agent/ui/message_blocks.py", "                self._draw_empty_hint(app, external=",
         "                if get_pref().mr_show_hint:\n                    self._draw_empty_hint(app, external=")
    panel = "studio/agent/ui/agent_panel.py"
    edit(panel, """            self._draw_messages(
                session,
                inspect_subagent=self._open_subagent_window,""",
         """            show_input = get_pref().mr_show_input or self._composer_waiting(session)
            self._draw_messages(
                session,
                show_input=show_input,
                inspect_subagent=self._open_subagent_window,""")
    edit(panel, "            self._draw_composer(session)\n        finally:",
         "            if show_input:\n                self._draw_composer(session)\n        finally:")
    anchor = '    def _draw_messages(\n        self,\n        session: "Session",\n        *,'
    edit(panel, anchor, anchor + "\n        show_input: bool = True,")
    anchor = '        read_only_history = foreign_history and not ContinuationComposer.eligible(session)'
    edit(panel, anchor, anchor + '\n        if not show_input:\n            reserved = 0.0')
    anchor = '            self._session_history.draw(self)'
    edit(panel, anchor, anchor + """
            from .....native.mcp.studio_tools import draw_plan_link
            draw_plan_link(CustomWidgets, imgui)""")
    anchor = '            "MRelayStudio capability registry (authoritative):",'
    edit("studio/agent/config.py", anchor, anchor + """
            "When offered, prefer mrelay_rust for direct Blender scene work. Query scene, "
            "use describe for unfamiliar arguments, group related changes in one atomic batch, "
            "and check results via measure or look. Respect the chosen creation route. "
            "When the user asks for a production plan, use mrelay_production stage, "
            "then wait for user approval. Staging is not execution.",""")
    router = "studio/agent/tools/router.py"
    anchor = "        return self._router.get_openai_tools(self._session)"
    legacy = """        from .....native.mcp.selection_review import turn_tools
        return turn_tools(self._session, self._router.get_openai_tools(self._session))"""
    if legacy in (src / router).read_text(encoding="utf-8"):
        anchor = legacy
    if "self._catalog.schemas(" not in (src / router).read_text("utf-8"):
        edit(router, anchor, """        tools = self._router.get_openai_tools(self._session)
        if is_scoped(self._session) or _tool_scope(self._session):
            return tools
        return self._catalog.schemas(tools, self._session, self._router._skills.registry,
                                     self.has_pending_subagents)""")
    anchor = "        self._pending_subagent_ids: dict[str, None] = dict.fromkeys(router._subagents.unreported_ids(session))"
    edit(router, anchor, anchor + """
        from .....native.mcp.turn_catalog import TurnCatalog
        self._catalog = TurnCatalog()""")
    anchor = "            # Approvals file under the root chat's permissions; this names the asking session."
    edit(router, anchor, """            if tool_name == "mrelay_find_tools" and self._catalog.available:
                if self.cancelled:
                    return MCPToolResult("Cancelled.", is_error=True)
                return MCPToolResult(self._catalog.discover(arguments_json))
""" + anchor)
    edit("studio/agent/skills/tools.py", "        if omitted:\n            tools.append(",
         "        if definitions:\n            tools.append(")
    skills = "studio/agent/skills/"
    edit(skills + "parser.py", 'raw_bytes.decode("utf-8")', 'raw_bytes.decode("utf-8-sig")')
    anchor = "        tools = self._router.get_openai_tools(self._session)"
    edit(router, anchor, anchor + """
        denied = self._catalog.denied(self._session, self._router._skills.registry)
        tools = [t for t in tools if t["function"]["name"] not in denied]""")
    anchor = '            if tool_name == "mrelay_find_tools" and self._catalog.available:'
    edit(router, anchor, '''            if tool_name in self._catalog.denied(self._session, self._router._skills.registry):
                return MCPToolResult("Tool disabled by an active Skill.", is_error=True)
''' + anchor)
    anchor = '            _RootSpec(self.bundled_root, SkillSource.BUNDLED.value, "bundled"),'
    edit(skills + "registry.py", anchor, anchor + '''
            _RootSpec(Path(__file__).resolve().parents[4] / "native" / "agent_skills",
                      SkillSource.BUNDLED.value, "mrelay"),''')
    compat = "from .....native.skills.compat import "
    edit(skills + "parser.py", "    values = _parse_frontmatter(frontmatter_text)",
         "    " + compat + "prepare, tool_list\n"
         "    values = prepare(frontmatter_text, instructions, path.parent.name, _parse_frontmatter, SkillParseError)")
    edit(skills + "parser.py", '    allowed_tools = _parse_allowed_tools(values.get("allowed-tools"))',
         '    allowed_tools = tool_list(values.get("allowed-tools", ""), SkillParseError)')
    edit(skills + "invocation.py", "    return ExplicitSkillInvocation(",
         '''    if not definition.extra_fields.get("user-invocable", True):
        return None
    return ExplicitSkillInvocation(''')
    edit(skills + "registry.py", '                    "configured_enabled": entry.configured_enabled,',
         '''                    "user_invocable": definition.extra_fields.get("user-invocable", True) if definition else False,
                    "configured_enabled": entry.configured_enabled,''')
    edit("studio/agent/ui/skill_menu.py", '        if not entry.get("enabled") or not entry.get("valid", True):',
         '        if not entry.get("user_invocable", True) or not entry.get("enabled") or not entry.get("valid", True):')
    tools = skills + "tools.py"
    anchor = "    def _catalog(self) -> tuple[str, int]:"
    edit(tools, anchor, '''    def _model_skills(self):
        return [d for d in self.registry.definitions()
                if not d.extra_fields.get("disable-model-invocation", False)]

''' + anchor)
    for line in ("            self.registry.definitions(),", "        definitions = self.registry.definitions()",
                 "        for definition in self.registry.definitions():"):
        edit(tools, line, line.replace("self.registry.definitions()", "self._model_skills()"))
    edit(tools, "        content = self.render_skill(definition)", '''        if definition.extra_fields.get("disable-model-invocation", False):
            return MCPToolResult("This Skill requires explicit user invocation.", is_error=True)
        args = arguments.get("arguments", "")
        if not isinstance(args, str):
            raise ValueError("Skill arguments must be text")
        content = self.render_skill(definition, args)''')
    edit(tools, '                                    "Exact Skill identifier from the catalog or skill_search."\n                                ),\n                            }',
         '''                                    "Exact Skill identifier from the catalog or skill_search."
                                ),
                            },
                            "arguments": {"type": "string", "description": "Optional Skill arguments."}''')
    edit(tools, "    def render_skill(definition: SkillDefinition) -> str:",
         '    def render_skill(definition: SkillDefinition, arguments: str = "") -> str:\n        ' + compat + 'expand_body')
    edit(tools, 'f"{definition.instructions}\\n"', 'f"{expand_body(definition, arguments)}\\n"')
    for prefix in ("parts.append(", "content = "):
        edit("studio/agent/runtime/service.py", prefix + "SkillTools.render_skill(invocation.definition)",
             prefix + "SkillTools.render_skill(invocation.definition, invocation.remaining_text)")
    # Direct router calls and the ACP bridge don't create an AgentToolTurn.
    # Search only the tools already exposed by the respective provider.
    anchor = "    def get_openai_tools(self, session: Session) -> list[dict]:\n        if (_tool_scope(session) or {}).get(\"kind\") == theme_scope.KIND:"
    edit(router, anchor, '''    def get_openai_tools(self, session: Session) -> list[dict]:
        from .....native.mcp.turn_catalog import TurnCatalog
        return TurnCatalog.offered(self._session_tools(session), session, self._skills.registry,
                                   is_scoped(session) or _tool_scope(session))

    def _session_tools(self, session: Session) -> list[dict]:
        if (_tool_scope(session) or {}).get("kind") == theme_scope.KIND:''')
    anchor = "development=blender_dev, training=self._training, themes=self._themes)"
    edit(router, anchor, '''development=blender_dev, training=self._training, themes=self._themes,
                                        skill_registry=self._skills.registry)''')
    anchor = "        with approvals_from(session.id):\n            return self.call(session, name, arguments, cancel, timeout=timeout)"
    edit(router, anchor, '''        if name == "mrelay_find_tools":
            return self._lookup(self.shared.schemas(session), arguments)
''' + anchor)
    anchor = "    def call_shared(self, session: Session, name: str, arguments: str, cancel: threading.Event,"
    edit(router, anchor, '''    @staticmethod
    def _lookup(tools, raw):
        from .....native.mcp.turn_catalog import TurnCatalog
        try:
            return MCPToolResult(TurnCatalog.lookup(tools, raw))
        except (TypeError, ValueError) as exc:
            return MCPToolResult(str(exc), is_error=True)

''' + anchor)
    anchor = "        if is_scoped(session):\n            if (scope(session).get(\"kind\") == theme_scope.KIND and tool_name in theme_scope.GENERATORS.values()):"
    edit(router, anchor, '''        from .....native.mcp.turn_catalog import TurnCatalog
        if tool_name in TurnCatalog.denied(session, self._skills.registry):
            return MCPToolResult("Tool disabled by an active Skill.", is_error=True)
        if tool_name == "mrelay_find_tools":
            if cancel.is_set():
                return MCPToolResult("Cancelled.", is_error=True)
            return self._lookup(self.get_openai_tools(session), arguments_json)
''' + anchor)
    shared = "studio/agent/tools/shared.py"
    anchor = "                 training: SessionToolProvider, themes: SessionToolProvider) -> None:"
    edit(shared, anchor, '''                 training: SessionToolProvider, themes: SessionToolProvider, skill_registry=None) -> None:
        self.skill_registry = skill_registry''')
    anchor = "    def schemas(self, session: Session) -> list[dict]:"
    edit(shared, anchor, anchor + '''
        tools = self._session_tools(session)
        if self.skill_registry is None:
            return tools
        from .....native.mcp.turn_catalog import TurnCatalog
        return TurnCatalog.offered(tools, session, self.skill_registry, scope(session))

    def _session_tools(self, session: Session) -> list[dict]:''')
    for path, data in files.items():
        compile(data, str(path), "exec")
    return files
