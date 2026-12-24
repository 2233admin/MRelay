"""Enforced tool boundary for dedicated image-to-scene conversations.

This is a session capability, independent of role prompts and permission mode.
Only the explicit UI entry creates it. Ordinary Genesis conversations retain
their existing tools. No Blender access is needed on the Agent worker thread.

The lead conversation (``image_scene``) creates its space, settles routes, starts
the scene build and models or checks its slots. Each hero of a build's crew works
in a fork with ``image_scene_build``: read-only scene tools, the modeling tools
and Skills, for the slots it was given (``owned_slots``) and nothing else.
"""
from __future__ import annotations

from contextlib import nullcontext
import json

from ..training import tool_scope as training_scope
from ..theme_collections import tool_scope as theme_scope
from .scene_build import BUILDS


SCENE_SCOPE = "image_scene"
# A hero of a scene build's crew: only its own slots.
BUILD_SCOPE = "image_scene_build"
# A conversation that only returns text (the card Rewrite and Translate actions): no tools at all.
TEXT_SCOPE = "text_only"
CREATE_TOOL = "create_scene_from_reference"
SLOTS_TOOL = "inspect_scene_refinement_slots"
ROUTES_TOOL = "edit_scene_slot_routes"
START_TOOL = "start_scene_build"
INSPECT_BUILD_TOOL = "inspect_scene_build"
PREPARE_TOOL = "prepare_forma_model"
APPLY_TOOL = "apply_forma_model"
BACKGROUND_TOOL = "build_in_background_blender"
CONTROL_TOOLS = frozenset({"todo_write", "question", "submit_plan"})
READ_TOOLS = frozenset({
    "get_objects_summary", "get_object_detail_summary", "get_screenshot_of_window_as_json",
    "get_screenshot_of_window_as_image", "get_screenshot_of_area_as_image",
})
# Tools the built-in scene provider runs (Blender main thread).
SCENE_TOOLS = frozenset({CREATE_TOOL, SLOTS_TOOL, ROUTES_TOOL}) | READ_TOOLS
# Tools of the scene build provider.
BUILD_TOOLS = frozenset({START_TOOL, INSPECT_BUILD_TOOL})
# Drafting tools: every call names the slots it models.
MODELING_TOOLS = frozenset({PREPARE_TOOL, APPLY_TOOL, BACKGROUND_TOOL})
SKILL_TOOLS = frozenset({"skill_load", "skill_read_resource", "skill_search"})
ALLOWED_TOOLS = SCENE_TOOLS | BUILD_TOOLS | MODELING_TOOLS | SKILL_TOOLS | CONTROL_TOOLS
HERO_TOOLS = (READ_TOOLS | frozenset({SLOTS_TOOL, INSPECT_BUILD_TOOL}) | MODELING_TOOLS | SKILL_TOOLS
              | frozenset({"todo_write", "question"}))
_SCENE_ARGUMENT_TOOLS = frozenset({SLOTS_TOOL, ROUTES_TOOL, START_TOOL, INSPECT_BUILD_TOOL})
MAX_OWNED_SLOTS = 64
_TEXT_ONLY = "This conversation only returns text; it cannot call tools."
_DENIED = "This image-to-scene conversation only supports its associated scene transaction and read-only inspection. Start a normal Agent Mode conversation for other actions."
_HERO_DENIED = "This hero only builds its own scene slots; it cannot use this tool."


def _lock(session):
    return getattr(getattr(session, "transcript", None), "lock", None) or nullcontext()


def bind_scene_session(session, request_id):
    """Called by Image to scene after creating a dedicated session, before send."""
    identifier = str(request_id or "")
    if not identifier or len(identifier) > 128:
        raise ValueError("The image-scene request identity is invalid")
    with _lock(session):
        session.tool_scope = {"schema": 1, "kind": SCENE_SCOPE,
                              "request_id": identifier, "scene_id": ""}


def bind_build_session(session, scene_id, build_id, owned_slots):
    """A hero's fork of a scene build: it models ``owned_slots`` of the space ``scene_id`` and nothing else."""
    slots = [str(slot) for slot in owned_slots]
    if (not scene_id or len(str(scene_id)) > 128 or not build_id or len(str(build_id)) > 128
            or not 1 <= len(slots) <= MAX_OWNED_SLOTS or any(not slot or len(slot) > 128 for slot in slots)):
        raise ValueError("The scene build assignment is invalid")
    with _lock(session):
        session.tool_scope = {"schema": 1, "kind": BUILD_SCOPE, "scene_id": str(scene_id),
                              "build_id": str(build_id), "owned_slots": slots}


def bind_text_session(session):
    """A conversation that answers in text only: it calls no tools and asks for no approvals."""
    with _lock(session):
        session.tool_scope = {"schema": 1, "kind": TEXT_SCOPE}


def scope(session):
    """Malformed persisted capabilities stay restricted instead of failing open."""
    raw = getattr(session, "tool_scope", None)
    if session.__dict__.get("training_scope_required", False):
        return training_scope.parse_scope(raw)
    if isinstance(raw, dict) and raw.get("kind") == theme_scope.KIND:
        return theme_scope.parse(raw)
    if raw is None or raw == {}:
        return None
    if isinstance(raw, dict) and raw.get("kind") == TEXT_SCOPE:
        return {"schema": 1, "kind": TEXT_SCOPE}
    if isinstance(raw, dict) and raw.get("kind") == training_scope.TRAINING_SCOPE:
        return training_scope.parse_scope(raw)
    if isinstance(raw, dict) and raw.get("kind") == BUILD_SCOPE:
        return _build_scope(raw)
    if (not isinstance(raw, dict) or raw.get("schema") != 1 or raw.get("kind") != SCENE_SCOPE
            or not isinstance(raw.get("request_id"), str) or not raw["request_id"]
            or len(raw["request_id"]) > 128 or not isinstance(raw.get("scene_id", ""), str)):
        return {"kind": "invalid"}
    return dict(raw)


def _build_scope(raw):
    slots = raw.get("owned_slots")
    if (raw.get("schema") != 1 or not isinstance(raw.get("scene_id"), str) or not raw["scene_id"]
            or len(raw["scene_id"]) > 128 or not isinstance(raw.get("build_id"), str) or not raw["build_id"]
            or not isinstance(slots, list) or not 1 <= len(slots) <= MAX_OWNED_SLOTS
            or any(not isinstance(slot, str) or not slot for slot in slots)):
        return {"kind": "invalid"}
    return {"schema": 1, "kind": BUILD_SCOPE, "scene_id": raw["scene_id"], "build_id": raw["build_id"],
            "owned_slots": list(slots)}


def is_scene_scope(session):
    """Whether the conversation is an image-to-scene lead or one of its build heroes."""
    value = scope(session)
    return bool(value) and value.get("kind") in (SCENE_SCOPE, BUILD_SCOPE)


def allowed_names(session):
    value = scope(session)
    if value is None:
        return None
    if value.get("kind") == theme_scope.KIND:
        return theme_scope.names(value)
    if value.get("kind") == training_scope.TRAINING_SCOPE:
        return training_scope.ALLOWED_TOOLS
    if value.get("kind") == BUILD_SCOPE:
        return HERO_TOOLS
    return ALLOWED_TOOLS if value.get("kind") == SCENE_SCOPE else frozenset()


def _slot_ids(name, arguments):
    """The slots a modeling call names, top level and in ``items``; ValueError when a draft names none."""
    entries = arguments.get("items") if isinstance(arguments.get("items"), list) else [arguments]
    found = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Invalid scoped tool arguments: items must be objects")
        slot = entry.get("slot_id", "")
        if not isinstance(slot, str) or not slot:
            raise ValueError(f"In a scene build every {name} item names its slot_id.")
        found.append(slot)
    return found


def _modeling_refusal(value, name, arguments):
    """A lead models slots of its own space that no hero is building; a hero only its own slots."""
    try:
        slots = _slot_ids(name, arguments)
    except ValueError as exc:
        return str(exc)
    for slot_id in slots:
        if value["kind"] == BUILD_SCOPE:
            if slot_id not in value["owned_slots"]:
                return f"Slot {slot_id} belongs to another hero or to the lead; build only your own slots."
            continue
        build, slot = BUILDS.of_slot(slot_id)
        if build is None or slot is None or build.scene_id != value.get("scene_id"):
            return f"Slot {slot_id} is not in this conversation's scene build; call start_scene_build first."
        if slot.writer and not build.crew_done:
            return f"{slot.name} is being built by {slot.writer_name or 'a hero'}; wait for the crew to finish."
    return ""


def check_call(session, name, arguments_json):
    """Return a refusal before routing, approvals, file binding or provider I/O."""
    value = scope(session)
    if value is None:
        return ""
    if value.get("kind") == theme_scope.KIND:
        return theme_scope.check(session, name, arguments_json)
    if value.get("kind") == training_scope.TRAINING_SCOPE:
        return training_scope.check_call(session, name, arguments_json)
    if value.get("kind") == TEXT_SCOPE:
        return _TEXT_ONLY
    if value.get("kind") == BUILD_SCOPE:
        if name not in HERO_TOOLS:
            return _HERO_DENIED
    elif value.get("kind") != SCENE_SCOPE or name not in ALLOWED_TOOLS:
        return _DENIED
    if name not in _SCENE_ARGUMENT_TOOLS | MODELING_TOOLS | {CREATE_TOOL}:
        return ""
    try:
        arguments = json.loads(arguments_json)
    except (ValueError, TypeError):
        return "Invalid scoped tool arguments: expected a JSON object"
    if not isinstance(arguments, dict):
        return "Invalid scoped tool arguments: expected a JSON object"
    if name == CREATE_TOOL and arguments.get("request_id") != value["request_id"]:
        return "This conversation can only create the scene for its frozen reference request"
    if name in _SCENE_ARGUMENT_TOOLS and (not value.get("scene_id") or arguments.get("scene_id") != value["scene_id"]):
        return "This conversation can only use slots in its own successfully created scene"
    if name in MODELING_TOOLS:
        return _modeling_refusal(value, name, arguments)
    return ""


def remember_created_scene(session, name, result):
    """Accept ownership only from the trusted built-in transaction's result."""
    if name != CREATE_TOOL or bool(getattr(result, "is_error", True)):
        return
    value = scope(session)
    if not value or value.get("kind") != SCENE_SCOPE:
        return
    try:
        data = json.loads(result.text)
    except (ValueError, TypeError, AttributeError):
        return
    if (not isinstance(data, dict) or data.get("request_id") != value["request_id"]
            or not isinstance(data.get("scene_id"), str) or not data["scene_id"]
            or len(data["scene_id"]) > 128):
        return
    with _lock(session):
        # Recheck if the session changed while a tool was waiting for Blender.
        current = scope(session)
        if current and current.get("request_id") == value["request_id"]:
            session.tool_scope = dict(current, scene_id=data["scene_id"])


def is_scoped(session):
    """The persisted training marker keeps a missing capability fail-closed."""
    return bool(session.__dict__.get("training_scope_required", False)) or getattr(session, "tool_scope", None) not in (None, {})
