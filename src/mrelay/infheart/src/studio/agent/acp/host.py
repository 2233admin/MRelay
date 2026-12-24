"""Persistent external sessions with one protocol connection per local conversation."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import logging
from pathlib import Path
import shlex
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

try:
    from ....logger import logger
except (ImportError, ValueError):  # Allow isolated loading in tests/tools, like the Agent service.
    logger = logging.getLogger(__name__)
from .client import ACPConnection, ACPError, EventHandler, PendingResponse, initialize
from .choices import AgentChoice, automatic_choice, choose, mapped_mode
from .codex_desktop import desktop_codex_env
from .dsh_models import DshModelOverlay, dsh_model_overlay, missing_model_error
from .events import SCENE_CONTEXT, THEME_CONTEXT, TRAINING_CONTEXT, OutputStreamTiming, TurnView, context_block, display_value, prompt_blocks, prompt_usage, tool_content
from .npm_runtime import prepare_npm_adapter
from .options import select_options
from .profiles import CLAUDE_ACP_PACKAGE, DSH_KEY, WORKBUDDY_KEY, AgentProfile
from .replay import HistoryReplay
from .questions import form_block
from ..visibility.quest import QUEST
from ..transcript import TextBlock
from ..usage import ContextSnapshot, RequestUsage

if TYPE_CHECKING:
    from .scene import SceneBridge
    from ..sessions import Session
    from ..transcript import Message


_scene_factory: Callable[[Session], SceneBridge] | None = None


def bind_scene_bridge(factory: Callable[[Session], SceneBridge]) -> None:
    global _scene_factory
    _scene_factory = factory


@dataclass
class ConnectedAgent:
    client: ACPConnection
    info: dict
    remote: str = ""
    scene: SceneBridge | None = None
    catalog: frozenset[str] | None = None
    dsh_patch: DshModelOverlay | None = None

    def is_claude(self) -> bool:
        return (self.info.get("agentInfo") or {}).get("name") == CLAUDE_ACP_PACKAGE

    def can_restore(self) -> bool:
        caps = self.info.get("agentCapabilities") or {}
        return bool(caps.get("loadSession") or "resume" in (caps.get("sessionCapabilities") or {}))

    def close(self) -> None:
        try:
            if self.scene:
                self.scene.close()
            caps = self.info.get("agentCapabilities", {}).get("sessionCapabilities") or {}
            self.client.close(self.remote if "close" in caps else "")
        finally:
            if self.dsh_patch is not None:
                self.dsh_patch.close()

    def refresh_dsh_models(self, method: str, params: dict, result: dict, handle: EventHandler,
                           cancel: threading.Event, current: Callable[[], bool]) -> dict:
        if self.dsh_patch is None or not self.dsh_patch.has_missing_models(result):
            return result
        caps = self.info.get("agentCapabilities", {}).get("sessionCapabilities") or {}
        remote = result.get("sessionId") or params.get("sessionId")
        if method != "session/options" and (not remote or not {"close", "resume"}.issubset(caps)):
            return result
        # DSH can answer the first catalogue request before loading its saved keys.
        # Retry once in the same process without changing the selected model or reasoning.
        if cancel.wait(0.35) or not current():
            raise ACPError("Cancelled")
        if method == "session/options":
            return self.client.request(method, params, handle, cancel, permitted=current)
        self.client.request("session/close", {"sessionId": remote}, handle, cancel, permitted=current)
        refreshed = self.client.request("session/resume", {**params, "sessionId": remote},
                                        handle, cancel, permitted=current)
        return {**result, **refreshed}

    def apply_choices(self, session: Session, handle: EventHandler, cancel: threading.Event,
                      current: Callable[[], bool]) -> None:
        # Model changes can replace the reasoning catalog. Use the acknowledged
        # options for the next choice, including immediately after session/load.
        model_key = session.acp_model_option.id if session.acp_model_option else ""
        # The agent's own permission mode follows the conversation's level and Plan.
        mode = next((item for item in session.acp_options or () if item.category == "mode"), None)
        if mode is not None:
            value = mapped_mode(tuple(key for key, _ in mode.choices), session.permission_mode,
                                session.interaction_mode == "plan", agent_key=session.acp_agent)
            if value:
                session.acp_selected_options[mode.id] = value
        selected = sorted(session.acp_selected_options.items(), key=lambda item: item[0] != model_key)
        for key, value in selected:
            options = session.acp_options or ()
            option = next((item for item in options if item.id == key), None)
            if option is None or not any(choice == value for choice, _ in option.choices):
                raise ACPError(f"The agent no longer offers {value}. Review the agent settings before sending.")
            if option.current == value:
                continue
            if option.legacy_model:
                self.client.request("session/set_model", {"sessionId": self.remote, "modelId": value},
                                    handle, cancel, permitted=current)
                options = tuple(replace(item, current=value) if item.id == key else item for item in options)
            else:
                try:
                    reply = self.client.request("session/set_config_option", {"sessionId": self.remote,
                        "configId": key, "value": value}, handle, cancel, permitted=current)
                except ACPError as error:
                    if (option.category == "model" and self.is_claude() and error.code == -32603
                            and str(error).endswith(" · model not changed")):
                        # The gateway rejected validation and Claude confirmed the old model remains active.
                        if option.current in ("", "default"):
                            session.acp_selected_options.pop(key, None)
                        else:
                            session.acp_selected_options[key] = option.current
                    raise
                options = select_options(reply, previous=options)
            session.set_acp_options(options)
            if not any(item.id == key and item.current == value for item in options):
                raise ACPError(f"The agent did not confirm {option.name}: {value}.")


class ACPRuntime:
    def __init__(self, startup_timeout: Callable[[str], float], *, dsh_overlay_dir: Path | None = None) -> None:
        self._startup_timeout = startup_timeout
        self._dsh_overlay_dir = dsh_overlay_dir
        self._connections: dict[str, ConnectedAgent] = {}
        self._lock = threading.Lock()
        # Agents (profile keys) whose last connection stopped at sign-in; the model list says 需登录.
        self.auth_required: set[str] = set()

    def can_change_tools(self, session: Session) -> bool:
        with self._lock:
            agent = self._connections.get(session.id)
        return not session.acp_setup_locked or agent is None or agent.can_restore()

    def _release(self, key: str, agent: ConnectedAgent) -> None:
        """Close ``agent``; the chat's slot is cleared only while it holds this agent, not a newer connection."""
        with self._lock:
            if self._connections.get(key) is agent:
                del self._connections[key]
        agent.close()

    def disconnect(self, key: str, *, background: bool = False) -> None:
        with self._lock:
            agent = self._connections.pop(key, None)
        if agent and background:
            if agent.scene:
                agent.scene.end()
            threading.Thread(target=agent.close, name="acp-setup-close", daemon=True).start()
        elif agent:
            agent.close()

    def close(self) -> None:
        with self._lock:
            keys = tuple(self._connections)
        for key in keys:
            self.disconnect(key)

    def file_changed(self) -> None:
        with self._lock:
            retired = tuple(self._connections.values())
            self._connections.clear()
        for agent in retired:
            if agent.scene:
                agent.scene.end()
            threading.Thread(target=agent.close, name="acp-file-close", daemon=True).start()

    def _connect(self, session_id: str, profile: AgentProfile, command: str, cwd: Path,
                 env: dict[str, str], handle: EventHandler, cancel: threading.Event,
                 current: Callable[[], bool], on_stage: Callable[[str], None], *,
                 prefer_desktop_codex: bool) -> tuple[ConnectedAgent, bool]:
        def connect(launch_env: dict[str, str]) -> ConnectedAgent:
            if cancel.is_set() or not current():
                raise ACPError("Cancelled")
            package = profile.npm_adapter_package
            if package:
                on_stage("npm")
                prepare_npm_adapter(command, package, launch_env, cwd, cancel, current,
                                    self._startup_timeout(profile.command))
                if cancel.is_set() or not current():
                    raise ACPError("Cancelled")
            on_stage("start")
            args = profile.args
            dsh_patch = None
            if profile.key == DSH_KEY and self._dsh_overlay_dir is not None:
                try:
                    dsh_patch = dsh_model_overlay(command, args, cwd, launch_env, cancel, self._dsh_overlay_dir,
                                                  warn=logger.warning)
                except RuntimeError as exc:
                    logger.warning("[ACP] %s", exc)
            try:
                if cancel.is_set() or not current():
                    raise ACPError("Cancelled")
                if dsh_patch is not None:
                    args += ("--patch", str(dsh_patch.path))
                if profile.key == WORKBUDDY_KEY and "--serve" in args:
                    client = ACPConnection([command, *args], cwd, launch_env, skip_startup_output=True)
                else:
                    client = ACPConnection([command, *args], cwd, launch_env)
            except BaseException:
                if dsh_patch is not None:
                    dsh_patch.close()
                raise
            agent = ConnectedAgent(client, {}, dsh_patch=dsh_patch)
            with self._lock:
                self._connections[session_id] = agent
            on_stage("handshake")
            try:
                agent.info = initialize(client, handle, cancel, timeout=self._startup_timeout(profile.command),
                                        permitted=current)
            except BaseException:
                self._release(session_id, agent)
                raise
            return agent

        desktop_env = desktop_codex_env(profile, env) if prefer_desktop_codex else None
        if desktop_env is not None:
            try:
                logger.info("[ACP] Using the desktop Codex CLI at %s", desktop_env["CODEX_PATH"])
                return connect(desktop_env), True
            except (ACPError, OSError) as exc:
                if cancel.is_set() or not current():
                    raise
                self.disconnect(session_id)
                logger.warning("[ACP] Desktop Codex failed to start, using the npm CLI: %s", exc)
        return connect(env), False

    def turn(self, session: Session, profile: AgentProfile, command: str, env: dict[str, str],
             cwd: Path, message: Message | None, cancel: threading.Event, current: Callable[[], bool],
             save: Callable[[Session], None], scene_enabled: Callable[[], bool], image_dir: Path,
             context: str = "", on_stage: Callable[[str], None] = lambda _stage: None, *,
             refresh_models: bool = False, catalog_only: bool = False) -> str:
        """Prepare the session's controls, or submit a real message through that session.

        ``context`` (conversation settings and the turns another model handled) goes ahead of
        the first prompt only.
        """
        with self._lock:
            agent = self._connections.get(session.id)
        def on_plan(todos: list[dict]) -> None:
            # The agent's plan is the conversation's task list (the drawer, the tracker card, 还差 N 项).
            session.todos = todos
            QUEST.todos_changed(session.id, todos)
            session.mark_updated()

        view = TurnView(session.transcript, profile.name, image_dir, message, on_plan)
        live = False
        claude_bypass = False
        replay: HistoryReplay | None = None
        saved_at = time.monotonic()
        started: float | None = None
        model_id = ""
        prompt_result: dict = {}
        timing = OutputStreamTiming()
        last_sample = 0.0
        followups: list[str] = []
        reauthenticated = False
        permission_requested = False

        def turn_permitted() -> bool:
            # Native bypass acts before the host can see a request. Stop the
            # in-flight turn when the user withdraws Full Access.
            return current() and (not claude_bypass or (
                session.permission_mode == "full" and session.interaction_mode != "plan"))

        def active() -> bool:
            return bool(agent and not agent.client.closed.is_set() and not cancel.is_set() and turn_permitted())

        def publish_timing(now: float) -> None:
            nonlocal last_sample
            if started is None or message is None or view.message is None:
                return
            session.usage.put(RequestUsage("acp:" + message.message_id, message_id=view.message.message_id,
                api_mode="acp", model_key=model_id, estimated_output=timing.visible_tokens,
                live_tokens_per_second=timing.rate if timing.previous is not None else None, seconds=now - started))
            last_sample = now

        def handle(method: str, params: dict) -> dict | PendingResponse | None:
            nonlocal saved_at, permission_requested
            belongs = params.get("sessionId") == session.acp_session_id
            if method == "session/update" and belongs and current() and not cancel.is_set():
                update = params.get("update") or {}
                kind = update.get("sessionUpdate")
                if kind == "config_option_update":
                    session.set_acp_options(select_options(update, previous=session.acp_options or ()))
                    return None
                if kind == "usage_update":
                    used, size = update.get("used"), update.get("size")
                    if type(used) is int and used >= 0 and type(size) is int and size > 0:
                        session.usage.context = ContextSnapshot(estimated_tokens=used, window=size, window_source="acp")
                    return None
            if replay is not None and belongs and current() and method == "session/update":
                replay.update(params.get("update") or {})
                return None
            if method == "elicitation/create":
                if not (live and belongs and active()):
                    return {"action": "cancel"}
                timing.previous = None
                publish_timing(time.monotonic())
                block = form_block(params)
                if block is None:
                    return {"action": "decline"}
                with session.transcript.lock:
                    view.assistant().blocks.append(block)
                    session.transcript.touch()
                save(session)
                asynchronous = ((params.get("_meta") or {}).get("codex") or {}).get("delivery") == "async"

                def poll(ended: bool, revoked: bool) -> dict | None:
                    with session.transcript.lock:
                        if revoked or not active():
                            if block.status == "waiting":
                                block.status, block.finished_at = "cancelled", time.time()
                                session.transcript.touch()
                            return {"action": "cancel"}
                        if block.status == "waiting":
                            return None
                        result = json.loads(block.result) if block.result else {"action": "cancel"}
                        if ended and asynchronous and result["action"] == "accept":
                            # ACP v1 has no turn-completion event for an agent-started idle turn.
                            # Dismiss the expired form and send the answer once through session/prompt
                            # so its reply, usage, scene lifetime and cancellation stay in this chat.
                            questions = {q["id"]: q for q in block.questions}
                            lines = []
                            for answer in block.answers:
                                question = questions[answer["question_id"]]
                                names = {o["id"]: o["label"] for o in question["options"]}
                                value = answer["custom"] or ", ".join(names[v] for v in answer["selected_option_ids"])
                                lines.append(question["question"] + "\n" + value)
                            if lines:
                                followups.append("\n\n".join(lines))
                            return {"action": "cancel"}
                        return result

                return PendingResponse(poll)
            if method == "session/request_permission":
                selected = ""
                if live and belongs and active():
                    permission_requested = True
                    permission = session.permission_mode
                    plan = session.interaction_mode == "plan"
                    if agent and agent.is_claude() and permission == "full" and not plan:
                        # Claude still asks for operations subject to native safety checks or explicit rules.
                        return {"outcome": {"outcome": "cancelled"}}
                    timing.previous = None
                    publish_timing(time.monotonic())
                    tool = params.get("toolCall") or {}
                    options = tuple((option["optionId"], option["name"], option["kind"])
                                    for option in params.get("options", ()) if option.get("optionId"))
                    known = view.tools.get(str(tool.get("toolCallId") or ""))
                    title = str(tool.get("title") or (known.tool_name if known else profile.name))
                    details = tool_content(tool.get("content") or []) or display_value(tool.get("rawInput", ""))
                    if known:
                        details = details or known.arguments
                        if known.tool_name not in title and known.tool_name not in details:
                            details = "\n".join(filter(None, (known.tool_name, details)))
                    selected = (automatic_choice(permission, plan, str(tool.get("kind") or ""), options)
                                or choose(session.id, AgentChoice(title, details, options), active))
                return {"outcome": {"outcome": "selected", "optionId": selected} if selected else {"outcome": "cancelled"}}
            if live and belongs and not cancel.is_set() and current() and method == "session/update":
                update = params.get("update") or {}
                view.update(update)
                now = time.monotonic()
                was_streaming = timing.previous is not None
                timing.observe(update, now)
                if (was_streaming and timing.previous is None) or (timing.previous == now and now - last_sample >= .25):
                    publish_timing(now)
                if now - saved_at >= 2.0 or update.get("sessionUpdate") == "tool_call":
                    save(session)
                    saved_at = now
            return None

        def authenticate(peer: ConnectedAgent) -> None:
            self.auth_required.add(profile.key)
            methods = tuple((item["id"], item.get("name") or item["id"], "login")
                            for item in peer.info.get("authMethods", ())
                            if item.get("id") and item.get("type", "agent") == "agent")
            if not methods:
                raise ACPError("Sign in to the agent and try again.", -32000)
            choice = choose(session.id, AgentChoice(
                "Sign in to {agent}", "Choose the account method provided by the agent.",
                methods, host_text=True, agent=profile.name), active)
            if not choice:
                raise ACPError("Sign in to the agent and try again.", -32000)
            peer.client.request("authenticate", {"methodId": choice}, handle, cancel, timeout=180, permitted=current)
            self.auth_required.discard(profile.key)

        def read_options(result: dict) -> None:
            options = select_options(result)
            if refresh_models or catalog_only:
                # A failed or incomplete discovery must not clear a usable picker.
                if not current() or cancel.is_set():
                    raise ACPError("Cancelled")
                if not any(option.category == "model" and option.choices for option in options):
                    raise ACPError("This agent offers no model choices.")
            session.set_acp_options(options)

        if not current():
            raise ACPError("Continue this conversation from its original workspace")
        if refresh_models and agent is not None and not agent.client.closed.is_set():
            # Applying unchanged choices on a warm connection makes no requests.
            # Query the live session when possible so its model overrides survive.
            caps = (agent.info.get("agentCapabilities") or {}).get("sessionCapabilities") or {}
            if "options" in caps:
                on_stage("models")
                params = {"cwd": str(cwd), "sessionId": agent.remote}
                read_options(agent.client.request("session/options", params, handle, cancel, permitted=current))
            elif agent.can_restore() or not session.acp_setup_locked:
                # Older peers only supply their catalogue on open/resume.
                reopen = agent.can_restore()
                self._release(session.id, agent)
                agent = None
                if not current() or cancel.is_set():
                    raise ACPError("Cancelled")
                if not reopen:
                    session.acp_session_id = ""
            else:
                raise ACPError("This agent cannot refresh models in an open conversation.")
        try:
            scene_factory = _scene_factory if scene_enabled() else None
            if message is not None and agent is not None and agent.scene is None and scene_factory is not None:
                # A settings-only connection can have no Blender endpoint yet.
                self.disconnect(session.id)
                agent = None
                if profile.key not in session.executor_seen:
                    session.acp_session_id = ""
            if agent and agent.scene and agent.catalog != agent.scene.tool_names():
                # Agents may cache tools at session creation. Reattach the same conversation
                # with a current endpoint before sending a turn that uses a changed workflow.
                if agent.can_restore() or not session.acp_session_id:
                    self.disconnect(session.id)
                    agent = None
                elif not any(item is not message for item in session.transcript.messages):
                    self.disconnect(session.id)
                    session.acp_session_id = ""
                    agent = None
            if message is not None and scene_factory is None and (
                    agent is None or agent.scene is None or agent.client.closed.is_set()):
                raise ACPError("Blender scene tools are disabled in the Agent configuration.")
            prefer_desktop_codex = True
            while agent is None or agent.client.closed.is_set():
                if agent is not None:
                    self._release(session.id, agent)
                agent, using_desktop_codex = self._connect(
                    session.id, profile, command, cwd, env, handle, cancel, current, on_stage,
                    prefer_desktop_codex=prefer_desktop_codex,
                )
                client = agent.client
                caps = agent.info.get("agentCapabilities") or {}
                session_caps = caps.get("sessionCapabilities") or {}
                discovery = message is None and not session.acp_selected_options and "options" in session_caps
                params = {"cwd": str(cwd)} if discovery else {"cwd": str(cwd), "mcpServers": []}
                if not discovery and scene_factory is not None:
                    agent.scene = scene_factory(session)
                    agent.catalog = agent.scene.tool_names()
                    http = bool((caps.get("mcpCapabilities") or {}).get("http"))
                    params["mcpServers"] = [agent.scene.specification(http=http)]
                method = "session/options" if discovery else "session/new"
                if session.acp_session_id:
                    params["sessionId"] = session.acp_session_id
                if session.acp_session_id and not discovery:
                    if caps.get("loadSession"):
                        method = "session/load"
                        replay = HistoryReplay(profile.name, image_dir)
                    elif "resume" in session_caps:
                        method = "session/resume"
                    else:
                        raise ACPError("This agent cannot reopen this session. Its local history is available; create a new chat to continue.")
                recovered_unsent_session = False
                recovered_dsh_session = False
                on_stage("models")
                try:
                    result = client.request(method, params, handle, cancel, permitted=current)
                except ACPError as error:
                    if (using_desktop_codex and not cancel.is_set() and current()
                            and str(error).startswith("Invalid request: unknown variant `permissionProfile/list`")):
                        logger.warning("[ACP] Desktop Codex does not support permissionProfile/list, using the npm CLI")
                        prefer_desktop_codex = False
                        self._release(session.id, agent)
                        agent = None
                        replay = None
                        continue
                    if (error.code == -32002 and agent.is_claude() and session.acp_session_id
                            and profile.key not in session.executor_seen):
                        # Claude cannot reopen a settings-only session after its process exits.
                        params.pop("sessionId")
                        replay = None
                        method = "session/options" if discovery else "session/new"
                        result = client.request(method, params, handle, cancel, permitted=current)
                        recovered_unsent_session = True
                    elif (message is None and method == "session/resume" and profile.key == DSH_KEY
                          and error.code == -32603 and missing_model_error(str(error))):
                        # DSH cannot resume a session pinned to a removed model. Attach a new
                        # remote session to the local chat and hand over its history on the next turn.
                        params.pop("sessionId", None)
                        method = "session/new"
                        result = client.request(method, params, handle, cancel, permitted=current)
                        recovered_dsh_session = True
                    elif error.code == -32000 and catalog_only:
                        self.auth_required.add(profile.key)
                        raise
                    elif error.code == -32000 and not agent.is_claude():
                        authenticate(agent)
                        reauthenticated = True
                        result = client.request(method, params, handle, cancel, permitted=current)
                    else:
                        raise
                result = agent.refresh_dsh_models(method, params, result, handle, cancel, current)
                if catalog_only:
                    agent.remote = result.get("sessionId") or ""
                read_options(result)
                self.auth_required.discard(profile.key)
                session.acp_prompt_caps = caps.get("promptCapabilities") or {}
                if discovery or catalog_only:
                    if recovered_unsent_session:
                        session.acp_session_id = ""
                        save(session)
                    self._release(session.id, agent)
                    return ""
                if replay is not None and not session.executor_mixed and not refresh_models:
                    # Once another model answered here, the local transcript is the whole conversation.
                    replay.merge(session.transcript, message)
                replay = None
                if method == "session/new":
                    remote = result.get("sessionId")
                    if not isinstance(remote, str) or not remote:
                        raise ACPError("Agent returned an empty session ID")
                    session.acp_session_id = remote
                if recovered_dsh_session:
                    model = session.acp_model_option
                    if model is not None:
                        selected_model = session.acp_selected_options.get(model.id)
                        if selected_model and not any(key == selected_model for key, _ in model.choices):
                            session.acp_selected_options.pop(model.id)
                            session.acp_selected_options.pop("reasoning_effort", None)
                    session.executor_seen.pop(profile.key, None)
                    session.executor_context.pop(profile.key, None)
                agent.remote = session.acp_session_id
                session.acp_cwd = str(cwd)
                save(session)
                break
            if not current():
                raise ACPError("Continue this conversation from its original workspace")
            selected_before = dict(session.acp_selected_options)
            try:
                agent.apply_choices(session, handle, cancel, current)
            except ACPError as error:
                session.acp_options_error = str(error)
                if session.acp_selected_options != selected_before and current() and not cancel.is_set():
                    save(session)
                raise
            if message is None:
                save(session)
                return ""
            claude_bypass = agent.is_claude() and any(
                option.category == "mode" and option.current == "bypassPermissions"
                for option in session.acp_options or ())
            live = True
            while True:
                if not turn_permitted():
                    cancel.set()
                    return "cancelled"
                if agent.scene:
                    def publish_assets(name: str, assets: list[dict], turn: TurnView = view) -> None:
                        turn.generation_assets(session, name, assets)
                        save(session)

                    agent.scene.begin(lambda: active() and scene_enabled(), publish_assets)
                inputs = prompt_blocks(message, session.acp_prompt_caps)
                if context:
                    inputs.insert(0, context_block(context))
                    context = ""
                hint = TRAINING_CONTEXT if session.training_scope_required else SCENE_CONTEXT
                if (session.tool_scope or {}).get("kind") == "theme_collection":
                    hint = THEME_CONTEXT
                inputs.append({"type": "text", "text": hint, "annotations": {"audience": ["assistant"]}})
                model_id = session.acp_model_option.current if session.acp_model_option else ""
                started = time.monotonic()
                prompt_result = {}
                permission_requested = False
                params = {"sessionId": session.acp_session_id, "prompt": inputs}
                try:
                    try:
                        prompt_result = agent.client.request("session/prompt", params, handle, cancel,
                                                             timeout=float("inf"), permitted=turn_permitted)
                    except ACPError as error:
                        # WorkBuddy may restore a session before authenticating its model request.
                        # Only repeat a rejected prompt before it produced any work or reply.
                        if (profile.key != WORKBUDDY_KEY or error.code != -32000 or reauthenticated
                                or permission_requested or view.message is not None or not active()):
                            raise
                        live = False
                        if agent.scene:
                            agent.scene.end()
                        authenticate(agent)
                        reauthenticated = True
                        live = True
                        if agent.scene:
                            agent.scene.begin(lambda: active() and scene_enabled(), publish_assets)
                        started = time.monotonic()
                        prompt_result = agent.client.request("session/prompt", params, handle, cancel,
                                                             timeout=float("inf"), permitted=turn_permitted)
                finally:
                    raw = prompt_result.get("usage")
                    usage = prompt_usage(raw if isinstance(raw, dict) else {})
                    reason = prompt_result.get("stopReason")
                    status = "cancelled" if cancel.is_set() or reason == "cancelled" else "completed" if reason else "interrupted"
                    session.usage.put(RequestUsage("acp:" + message.message_id,
                        message_id=view.message.message_id if view.message else "", model_key=model_id,
                        api_mode="acp", status=status, final_usage=any(value is not None for value in usage.values()),
                        usage=usage, seconds=time.monotonic() - started,
                        first_output_seconds=timing.first - started if timing.first is not None else None,
                        estimated_output=timing.visible_tokens,
                        stream_seconds=timing.seconds, stream_tokens=timing.tokens))
                if not followups or not active() or reason != "end_turn":
                    return str(reason or "")
                message = session.transcript.add_message("user")
                message.blocks.append(TextBlock(text="\n\n".join(followups)))
                followups.clear()
                view = TurnView(session.transcript, profile.name, image_dir, message, on_plan)
                timing = OutputStreamTiming()
                save(session)
        except Exception as error:
            with self._lock:
                stored = self._connections.get(session.id)
            # A cancelled turn leaves alone a connection that a newer choice made for this chat.
            if stored is not None and (stored is agent or not cancel.is_set()):
                self.disconnect(session.id)
            if profile.key == WORKBUDDY_KEY and isinstance(error, ACPError) and error.code == -32000:
                self.auth_required.add(profile.key)
            if agent and agent.is_claude() and isinstance(error, ACPError) and error.code == -32000:
                self.auth_required.add(profile.key)
                cli = env.get("CLAUDE_CODE_EXECUTABLE") or "claude"
                terminal = "PowerShell" if sys.platform == "win32" else "Terminal"
                command = ("& '" + cli.replace("'", "''") + "' auth login" if sys.platform == "win32"
                           else shlex.join((cli, "auth", "login")))
                raise ACPError(f"Sign in to Claude Code in {terminal}, then retry.\n{command}", error.code) from error
            raise
        finally:
            if agent and agent.scene:
                agent.scene.end()
