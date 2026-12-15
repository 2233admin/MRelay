"""The settings a new chat starts with: the user's last choices, or the defaults.

The composer's mode menu (Execute or Plan, Team, Demo with its pace and hero count, the generation
placeholder, the creation method), the
permission level and the model with its reasoning level belong to each chat. An external
agent (Codex, OpenCode) is a model too: ``acp_agent`` names it, with its own model choices.
A new chat used to start from the defaults every time; now it starts from the
values the user last chose by hand, unless "New chat settings" is set to
restore the defaults. Existing chats keep their own values, subtasks still
follow their main chat, and training and scheduled chats are unaffected
(they set their own values after creation).

Pure Python: the Agent config stores the dict, the panel captures it.
"""
from __future__ import annotations

from typing import Any

from .creation_strategy import CREATION_MODES, normalize_mode

INTERACTION_MODES = ("agent", "plan")
PERMISSION_MODES = ("ask", "auto", "full")
FIELDS = ("interaction_mode", "team_mode", "demo_mode", "demo_speed", "demo_step", "demo_heroes", "demo_crew",
          "generation_placeholder", "creation_mode", "permission_mode", "model_key", "reasoning_by_model",
          "acp_agent", "acp_selected_options")
# The demo menu's hero count: 0 lets the task decide, 1–8 is exactly that many.
MAX_DEMO_HEROES = 8
MAX_REASONING_MODELS = 16


def normalize(raw: object, speeds: tuple[float, ...]) -> dict[str, Any]:
    """Only the fields above, each valid; anything else is dropped."""
    raw = raw if isinstance(raw, dict) else {}
    settings: dict[str, Any] = {}
    if raw.get("interaction_mode") in INTERACTION_MODES:
        settings["interaction_mode"] = raw["interaction_mode"]
    for key in ("team_mode", "demo_mode", "demo_step", "generation_placeholder"):
        if isinstance(raw.get(key), bool):
            settings[key] = raw[key]
    heroes = raw.get("demo_heroes")
    if type(heroes) is int and 0 <= heroes <= MAX_DEMO_HEROES:
        settings["demo_heroes"] = heroes
    crew = raw.get("demo_crew")
    if type(crew) is int and 1 <= crew <= MAX_DEMO_HEROES:
        settings["demo_crew"] = crew
    speed = raw.get("demo_speed")
    if isinstance(speed, (int, float)) and not isinstance(speed, bool) and float(speed) in speeds:
        settings["demo_speed"] = float(speed)
    creation = raw.get("creation_mode")
    if creation == "" or creation in (*CREATION_MODES, "manual"):
        settings["creation_mode"] = normalize_mode(creation) if creation else ""
    if raw.get("permission_mode") in PERMISSION_MODES:
        settings["permission_mode"] = raw["permission_mode"]
    if isinstance(raw.get("model_key"), str):
        settings["model_key"] = raw["model_key"].strip()
    levels = raw.get("reasoning_by_model")
    if isinstance(levels, dict):
        kept = {str(key): str(value) for key, value in levels.items()
                if isinstance(key, str) and key and isinstance(value, str) and value}
        settings["reasoning_by_model"] = dict(list(kept.items())[-MAX_REASONING_MODELS:])
    if isinstance(raw.get("acp_agent"), str):
        settings["acp_agent"] = raw["acp_agent"].strip()[:64]
    options = raw.get("acp_selected_options")
    if isinstance(options, dict):
        settings["acp_selected_options"] = {key[:128]: value[:256] for key, value in list(options.items())[:16]
                                            if isinstance(key, str) and key and isinstance(value, str)}
    return settings


def capture(session: Any) -> dict[str, Any]:
    """The composer values of ``session`` as they would be saved."""
    return {
        "interaction_mode": session.interaction_mode,
        "team_mode": bool(session.team_mode),
        "demo_mode": bool(session.demo_mode),
        "demo_speed": float(session.demo_speed),
        "demo_step": bool(session.demo_step),
        "demo_heroes": int(session.demo_heroes),
        "demo_crew": int(session.demo_crew),
        "generation_placeholder": bool(session.generation_placeholder),
        "creation_mode": str(session.creation_mode or ""),
        "permission_mode": session.permission_mode,
        "model_key": str(session.model_key or ""),
        "reasoning_by_model": dict(session.reasoning_by_model),
        "acp_agent": str(session.acp_agent or ""),
        "acp_selected_options": dict(session.acp_selected_options) if session.acp_agent else {},
    }


def apply(session: Any, settings: dict[str, Any], *, model_available=lambda _key: True,
          agent_available=lambda _key: False) -> None:
    """Give a freshly created chat the saved values.

    A saved model that is no longer configured is skipped, so the chat follows
    the default model; its reasoning levels are kept for when it returns. So is
    an external agent whose launch profile was removed.
    """
    for key in ("interaction_mode", "team_mode", "demo_mode", "demo_speed", "demo_step", "demo_heroes", "demo_crew",
                "generation_placeholder", "creation_mode", "permission_mode"):
        if key in settings:
            setattr(session, key, settings[key])
    model_key = settings.get("model_key", "")
    if model_key and model_available(model_key):
        session.model_key = model_key
    if settings.get("reasoning_by_model"):
        session.reasoning_by_model = dict(settings["reasoning_by_model"])
    agent = settings.get("acp_agent", "")
    if agent and agent_available(agent):
        session.select_executor(agent)
        session.acp_selected_options = dict(settings.get("acp_selected_options") or {})
