"""``place_build_placeholder``: a box in the scene where something the Agent models itself will land.

The Agent places it as soon as it knows an object's size and route (Forma, a background Blender or generation), so
the user sees where the object will stand while the script is written and run. Drafts and background builds name
its ``placeholder_id``: the placeholder shows their progress and parts, and the result lands where it stands when it
is applied, at its turn. The user may move, turn, copy or resize it meanwhile; a resized box asks for the next
draft at its new size. Its × keeps the result out of the scene; the drafts stay in the conversation.

The tool is offered while the conversation's "Generation placeholder" switch is on. Pure Python: placeholders live
in ``core/generation_placeholders.py`` and the scene view draws them on Blender's main thread.
"""

from __future__ import annotations

import json
import math
import threading

from ...core.generation_placeholders import (BUILD_ROUTES, PLACEHOLDERS, SWITCH, VIEW, call_row, call_speaker,
                                             running_builds, spot_for)
from .. import project_context
from ..mcp import MCPToolResult
from ..sessions import Session
from .blender_scene.spec import object_schema, string_param
from .call_identity import current_tool_call

PLACE_BUILD_PLACEHOLDER = "place_build_placeholder"
# A build box is at least this large and at most this large on each side (metres).
MIN_SIDE = 0.001
MAX_SIDE = 1000.0
_VECTOR = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}
_SCHEMA = {
    "type": "function",
    "function": {
        "name": PLACE_BUILD_PLACEHOLDER,
        "description": (
            "Show where an object you are about to model will stand: a dashed box of its size in the scene, in the "
            "color of whoever asked for it. Call it as soon as you know the size and route, before writing the "
            "script, then pass the returned placeholder_id to prepare_forma_model or build_in_background_blender. "
            "The result lands where the box stands when it is applied; the user may move, turn or resize it "
            "meanwhile. Without location_m it stands at the centre of the user's view, beside other placeholders."
        ),
        "parameters": object_schema({
            "name": string_param("Short name of the object, as the user would say it."),
            "size_m": {**_VECTOR, "description": "Width, depth and height of the object in metres (X, Y, Z)."},
            "location_m": {**_VECTOR, "description": "Optional bottom centre of the box in world metres."},
            "rotation_z": {"type": "number", "description": "Optional turn about Z in degrees."},
            "route": string_param("How the object will be made.", enum=BUILD_ROUTES),
        }, required=("name", "size_m", "route")),
    },
}


def _vector(value: list | None, name: str, *, low: float, high: float) -> tuple[float, float, float]:
    if (not isinstance(value, list) or len(value) != 3
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError(f"{name} must contain three finite numbers in metres.")
    if any(not low <= item <= high for item in value):
        raise ValueError(f"{name} must stay between {low} and {high} metres.")
    return float(value[0]), float(value[1]), float(value[2])


class BuildPlaceholderTools:
    """The ``place_build_placeholder`` tool for conversations whose placeholder switch is on."""

    def handles(self, name: str) -> bool:
        return name == PLACE_BUILD_PLACEHOLDER

    def marks_call_start(self, _name: str) -> bool:
        return False

    @staticmethod
    def offered(session: Session) -> bool:
        return SWITCH.enabled and session.__dict__.get("generation_placeholder") is True

    def get_openai_tools(self, session: Session) -> list[dict]:
        return [_SCHEMA] if self.offered(session) else []

    def call(self, session: Session, name: str, arguments_json: str, _cancel: threading.Event, *,
             timeout: float | None = None) -> MCPToolResult:
        del timeout
        if name != PLACE_BUILD_PLACEHOLDER:
            return MCPToolResult(f"Unknown placeholder tool: {name}", is_error=True)
        if not self.offered(session):
            return MCPToolResult("The Generation placeholder switch is off in this conversation; model without "
                                 "a placeholder.", is_error=True)
        try:
            arguments = json.loads(arguments_json or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("Expected a JSON object.")
            return self._place(session, arguments)
        except ValueError as exc:
            return MCPToolResult(str(exc), is_error=True)

    def _place(self, session: Session, arguments: dict) -> MCPToolResult:
        unknown = set(arguments) - {"name", "size_m", "location_m", "rotation_z", "route"}
        if unknown:
            raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}.")
        name = arguments.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a nonempty string.")
        route = arguments.get("route")
        if route not in BUILD_ROUTES:
            raise ValueError(f"route must be one of {', '.join(BUILD_ROUTES)}.")
        dims = _vector(arguments.get("size_m"), "size_m", low=MIN_SIDE, high=MAX_SIDE)
        turn = arguments.get("rotation_z", 0.0)
        if type(turn) not in (int, float) or not math.isfinite(turn):
            raise ValueError("rotation_z must be a finite number of degrees.")
        owner = str(session.root_session_id or "").strip() or session.id
        call = current_tool_call()
        speaker = call_speaker(session, call)
        given = arguments.get("location_m")
        if given is not None:
            location = _vector(given, "location_m", low=-1e6, high=1e6)
        else:
            anchor = VIEW.get()
            taken = tuple(item.location for item in running_builds(owner))
            location = spot_for(anchor, "build", 0, 1, max(dims[0], dims[1]), taken)
        row = call_row(session, call)
        item = PLACEHOLDERS.add_build(owner, name.strip(), dims, location, float(turn) % 360.0, route=route,
                                      actor=str(speaker.get("role_state_id", "")),
                                      actor_name=str(speaker.get("name", "")),
                                      row=f"{owner}:{row}" if row and given is None else "",
                                      fixed=given is not None, guard=project_context.capture_guard())
        return MCPToolResult(json.dumps({
            "placeholder_id": item.id, "name": item.name, "route": item.route,
            "size_m": [round(value, 6) for value in dims],
            "location_m": [round(value, 6) for value in item.location], "rotation_z": item.rotation_z,
        }, ensure_ascii=False, separators=(",", ":")))


__all__ = ["BuildPlaceholderTools", "PLACE_BUILD_PLACEHOLDER"]
