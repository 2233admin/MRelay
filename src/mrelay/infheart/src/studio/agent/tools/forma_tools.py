"""Draft named Forma assemblies off-thread, several at once, and land them through Blender's scene tools.

``prepare_forma_model`` takes up to MAX_PREPARE_ITEMS independent drafts in one call. They all run in the shared
Forma pool (``forma_runtime.FormaPool``) at the same time and each comes back on its own: ok with its parts, bounds,
diagnostics and preview, or with its error, so one bad script never costs the others. A draft for a build
placeholder moves that placeholder along (running, then its first parts); a draft for a scene slot starts with the
slot's size header (``refinement/scene_build.py``).

``apply_forma_model`` lands up to MAX_APPLY_ITEMS drafts through the landing queue (``landing_queue.py``): one per
frame, the drafts of one call in one wave, one Undo step. A draft lands where its build placeholder stands now, as
a new exact-size version of its scene slot, at a given location, or where it was authored.

The single-draft form of both tools (name/script/expected_parts, draft_id/replace_draft_id/location_m at the top
level) is still accepted and answered in its earlier shape: conversations from earlier versions use it.
"""

from __future__ import annotations

import base64
import json
import math
import re
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ....logger import logger
from ...assets.paths import app_temp_dir
from ...core.generation_placeholders import PLACEHOLDERS, Placeholder, placeholder_matrix, rotation_matrix
from ...refinement import scene_build
from .. import forma_runtime, project_context
from ..mcp import MCPImage, MCPToolResult
from .blender_scene import BlenderSceneTools, runtime
from .blender_scene.json_types import JsonObject, JsonValue
from .blender_scene.spec import ToolContext, ToolOutcome, ToolSpec, object_schema, string_param
from .landing_queue import LANDINGS, LandingTicket
from .main_thread import STATUS_DONE, DeferredJob, MainThreadRunner

if TYPE_CHECKING:
    from bpy.types import Scene

    from ..sessions import Session
    from .blender_dev_tools import ApprovalCallable
    from .main_thread import Dispatcher


PREPARE_FORMA_MODEL = "prepare_forma_model"
APPLY_FORMA_MODEL = "apply_forma_model"
MAX_PREPARE_ITEMS = 8
MAX_APPLY_ITEMS = 16
# Drafts one conversation keeps (a scene build's slots), and the whole add-on.
MAX_SESSION_DRAFTS = 64
_MAX_DRAFTS = 256
_BIND_SECONDS = 30.0
_LANDING_SECONDS = 120.0
# A draft whose size differs from its placeholder or slot by more than this share on an axis gets a warning.
SIZE_TOLERANCE = 0.05
_NAME_BYTES = 60
_UNITS = re.compile(r"""\bunits\(\s*["'](\w+)["']\s*\)""")
_SCENE_CHANGED = "The Blender project or scene changed. Prepare a new Forma draft in the current scene."
_PREPARE_KEYS = frozenset({"name", "script", "expected_parts", "placeholder_id", "slot_id"})
_APPLY_KEYS = frozenset({"draft_id", "placeholder_id", "slot_id", "location_m", "replace_draft_id"})

_LOCATION = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3,
             "description": "Optional XYZ position in metres for the model's authored origin."}
_PREPARE_ITEM = {
    "type": "object",
    "properties": {
        "name": string_param("Name of the Blender assembly, at most 60 UTF-8 bytes."),
        "script": string_param("Complete Forma-Pipe source, including units and all named parts."),
        "expected_parts": {
            "type": "array", "items": {"type": "string"}, "maxItems": forma_runtime.MAX_PARTS,
            "description": "Optional complete list of the expected mesh part names. Compared with the actual draft.",
        },
        "placeholder_id": string_param(
            "Optional build placeholder from place_build_placeholder: it shows this draft, and the draft lands "
            "where it stands."),
        "slot_id": string_param(
            "Optional scene slot this draft builds in a scene build. Its script starts with the slot's sizes in "
            "millimetres."),
    },
    "required": ["name", "script"],
    "additionalProperties": False,
}
_PREPARE_SCHEMA = {
    "type": "function",
    "function": {
        "name": PREPARE_FORMA_MODEL,
        "description": (
            "Build and validate local Forma-Pipe model drafts for new dimensioned parts and named assemblies. "
            "Send every independent draft in one call as items (up to 8): they run at the same time and each "
            "returns on its own. Each script is complete, with explicit units and a top-level assignment for each "
            "editable part; add section, features and clearance queries for the dimensions or fits that need "
            "checking. A scene-slot draft (slot_id) works in millimetres and starts with slot_sx, slot_sy and "
            "slot_sz (the slot's size, bottom centre at the origin) and, for each slot it fits to, ref_<key>_sx/"
            "_sy/_sz, its centre ref_<key>_x/_y/_z and a helper solid _ref_<key>: build to those sizes and check "
            "fits with clearance(). Returns each draft's ok, draft_id, parts, bounds_m, diagnostics and warnings, "
            "or its error, and one preview per successful draft, in order. Apply verified drafts with "
            "apply_forma_model."
        ),
        "parameters": object_schema({
            "items": {"type": "array", "minItems": 1, "maxItems": MAX_PREPARE_ITEMS, "items": _PREPARE_ITEM,
                      "description": "The drafts to build at once."},
        }, required=("items",)),
    },
}
_APPLY_ITEM = {
    "type": "object",
    "properties": {
        "draft_id": string_param("A draft_id from prepare_forma_model in this conversation."),
        "placeholder_id": string_param("Optional build placeholder to land at; defaults to the draft's own."),
        "slot_id": string_param("Optional scene slot to land as a new version; defaults to the draft's own."),
        "location_m": _LOCATION,
        "replace_draft_id": string_param(
            "Optional applied draft from this conversation to update in place; keeps its root and placement."),
    },
    "required": ["draft_id"],
    "additionalProperties": False,
}


@dataclass
class _Draft:
    session_id: str
    epoch: int
    scene_uid: int
    name: str
    script: str
    evaluation: forma_runtime.FormaEvaluation
    directory: tempfile.TemporaryDirectory
    placeholder_id: str = ""
    slot_id: str = ""
    # The script without the slot header, and the sizes that header gave (a scene build re-runs it).
    body: str = ""
    refs: dict[str, list[float]] = field(default_factory=dict)
    receipt: JsonObject | None = None
    identity: JsonObject | None = None
    landing: bool = False
    id: str = ""

    @property
    def bounds_m(self) -> list[list[float]]:
        scale = forma_runtime.METERS_PER_UNIT[self.evaluation.unit]
        parts = self.evaluation.parts
        return [[min(part.minimum[axis] for part in parts) * scale for axis in range(3)],
                [max(part.maximum[axis] for part in parts) * scale for axis in range(3)]]


@dataclass(frozen=True)
class _PrepareItem:
    name: str
    script: str
    expected: tuple[str, ...]
    placeholder_id: str = ""
    slot_id: str = ""


@dataclass(frozen=True)
class _ApplyItem:
    draft_id: str
    placeholder_id: str = ""
    slot_id: str = ""
    location: tuple[float, float, float] | None = None
    replace_id: str = ""


def _scene_uid() -> int:
    scene, _view_layer = runtime.resolve_scene_and_view_layer()
    return scene.session_uid


def _text(value: JsonValue, name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise forma_runtime.FormaError(f"{name} must be a string.")
    return value.strip()


def _prepare_item(raw: JsonValue) -> _PrepareItem:
    if not isinstance(raw, dict):
        raise forma_runtime.FormaError("Each item must be an object with name and script.")
    unknown = set(raw) - _PREPARE_KEYS
    if unknown:
        raise forma_runtime.FormaError(
            f"Unknown draft fields: {', '.join(sorted(unknown))}. Use name, script, expected_parts, "
            "placeholder_id and slot_id.")
    name, script = raw.get("name"), raw.get("script")
    if (not isinstance(name, str) or not name.strip() or not name.isprintable()
            or len(name.strip().encode()) > _NAME_BYTES):
        raise forma_runtime.FormaError("Provide a printable assembly name of at most 60 UTF-8 bytes.")
    if not isinstance(script, str):
        raise forma_runtime.FormaError("Provide the complete Forma-Pipe source in script.")
    expected = raw.get("expected_parts", [])
    if (not isinstance(expected, list) or len(expected) > forma_runtime.MAX_PARTS
            or any(not isinstance(item, str) or not item for item in expected)):
        raise forma_runtime.FormaError("expected_parts must be an array of nonempty part names.")
    return _PrepareItem(name.strip(), script, tuple(expected), _text(raw.get("placeholder_id"), "placeholder_id"),
                        _text(raw.get("slot_id"), "slot_id"))


def prepare_items(arguments: JsonObject) -> tuple[tuple[_PrepareItem, ...], bool]:
    """The drafts a prepare call asks for, and whether it used the single-draft form."""
    if "items" in arguments:
        if set(arguments) != {"items"}:
            raise forma_runtime.FormaError("Send the drafts in items only, without top-level name or script.")
        raw = arguments["items"]
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except ValueError:
                raw = None
        if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_PREPARE_ITEMS:
            raise forma_runtime.FormaError(f"items must hold 1–{MAX_PREPARE_ITEMS} drafts.")
        return tuple(_prepare_item(item) for item in raw), False
    if set(arguments) - {"name", "script", "expected_parts"}:
        raise forma_runtime.FormaError("Use items, or name, script and expected_parts, to prepare a Forma draft.")
    return (_prepare_item(arguments),), True


def _location(value: JsonValue) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if (not isinstance(value, list) or len(value) != 3
            or any(type(item) not in (int, float) or not math.isfinite(item) for item in value)):
        raise ValueError("location_m must contain three finite XYZ values in metres.")
    return float(value[0]), float(value[1]), float(value[2])


def _apply_item(raw: JsonValue) -> _ApplyItem:
    if not isinstance(raw, dict):
        raise ValueError("Each item must be an object with a draft_id.")
    unknown = set(raw) - _APPLY_KEYS
    if unknown:
        raise ValueError(f"Unknown apply fields: {', '.join(sorted(unknown))}.")
    draft_id = raw.get("draft_id")
    if not isinstance(draft_id, str) or not draft_id.strip():
        raise ValueError("Each item needs the draft_id of a prepared draft.")
    item = _ApplyItem(draft_id.strip(), _string(raw.get("placeholder_id")), _string(raw.get("slot_id")),
                      _location(raw.get("location_m")), _string(raw.get("replace_draft_id")))
    if sum(bool(value) for value in (item.placeholder_id, item.slot_id, item.location is not None)) > 1:
        raise ValueError("Give at most one of placeholder_id, slot_id and location_m for a draft.")
    return item


def _string(value: JsonValue) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError("Draft, placeholder and slot IDs must be strings.")
    return value.strip()


def apply_items(arguments: JsonObject) -> tuple[tuple[_ApplyItem, ...], bool]:
    """The drafts an apply call lands, and whether it used the single-draft form."""
    items = arguments.get("items")
    if items is not None and items != []:
        if any(arguments.get(key) is not None for key in ("draft_id", "replace_draft_id", "location_m")):
            raise ValueError("Send the drafts in items only, without a top-level draft_id.")
        if isinstance(items, str):
            try:
                items = json.loads(items)
            except ValueError:
                items = None
        if not isinstance(items, list) or not 1 <= len(items) <= MAX_APPLY_ITEMS:
            raise ValueError(f"items must hold 1–{MAX_APPLY_ITEMS} drafts.")
        found = tuple(_apply_item(item) for item in items)
        if len({item.draft_id for item in found}) != len(found):
            raise ValueError("Each draft lands once per call.")
        return found, False
    return (_apply_item({key: arguments[key] for key in ("draft_id", "location_m", "replace_draft_id")
                         if arguments.get(key) is not None}),), True


def _draft_entry(index: int, draft: _Draft, warnings: list[str], preview: int) -> JsonObject:
    evaluation = draft.evaluation
    entry: JsonObject = {
        "index": index, "name": draft.name, "ok": True, "draft_id": draft.id, "unit": evaluation.unit,
        "parts": [{"name": part.name, "min": list(part.minimum), "max": list(part.maximum)}
                  for part in evaluation.parts],
        "bounds_m": [[round(value, 6) for value in corner] for corner in draft.bounds_m],
        "diagnostics": list(evaluation.diagnostics), "preview": preview,
    }
    if warnings:
        entry["warnings"] = warnings
    if draft.placeholder_id:
        entry["placeholder_id"] = draft.placeholder_id
    if draft.slot_id:
        entry["slot_id"] = draft.slot_id
    return entry


def size_warning(bounds_m: list[list[float]], dims: tuple[float, float, float] | list[float], what: str) -> str:
    """A note when a draft's size differs from its box by more than SIZE_TOLERANCE on an axis."""
    size = [high - low for low, high in zip(bounds_m[0], bounds_m[1])]
    if all(abs(a - b) <= SIZE_TOLERANCE * max(b, 1e-6) for a, b in zip(size, dims)):
        return ""
    return (f"The draft measures {' × '.join(f'{value:.3f}' for value in size)} m; {what} is "
            f"{' × '.join(f'{value:.3f}' for value in dims)} m.")


def part_boxes(draft: _Draft) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
    """The draft's parts in metres from its bottom centre: what its build placeholder shows inside its box."""
    scale = forma_runtime.METERS_PER_UNIT[draft.evaluation.unit]
    low, high = draft.bounds_m
    base = ((low[0] + high[0]) * .5, (low[1] + high[1]) * .5, low[2])
    return tuple((tuple(part.minimum[axis] * scale - base[axis] for axis in range(3)),
                  tuple(part.maximum[axis] * scale - base[axis] for axis in range(3)))
                 for part in draft.evaluation.parts)


def placement_at(matrix: tuple[float, ...], bounds_m: list[list[float]]) -> list[float]:
    """The world matrix (16 numbers, row by row, metres) that sets a draft's bottom centre on a box's bottom
    centre, turned as the box is: where a draft lands in its build placeholder."""
    turn = rotation_matrix(matrix)
    low, high = bounds_m
    base = ((low[0] + high[0]) * .5, (low[1] + high[1]) * .5, low[2])
    result = list(turn)
    for row in range(3):
        result[row * 4 + 3] = turn[row * 4 + 3] - sum(turn[row * 4 + column] * base[column] for column in range(3))
    return result


class FormaTools:
    def __init__(
        self,
        scene_tools_enabled: Callable[[], bool],
        approval: ApprovalCallable | None = None,
        dispatcher: Dispatcher | None = None,
    ) -> None:
        self._enabled = scene_tools_enabled
        self._runner = MainThreadRunner(dispatcher)
        self._lock = threading.Lock()
        self._closed = False
        self._drafts: dict[str, _Draft] = {}
        # Pool jobs of drafts for build placeholders: their placeholder beats while the job runs.
        self._jobs: dict[str, str] = {}
        self._unsubscribe: Callable[[], None] | None = None
        self._apply_tools = BlenderSceneTools(lambda _session: None, approval, dispatcher, specs=(ToolSpec(
            name=APPLY_FORMA_MODEL,
            description=(
                "Land verified drafts from prepare_forma_model in the current Blender scene: up to 16 in items, "
                "all in one Undo step. Each draft lands where its build placeholder stands now, as a new version "
                "of its scene slot, at location_m, or where it was authored; replace_draft_id updates an applied "
                "assembly in place. Returns each draft's receipt with measured world bounds and Blender material "
                "names, or its error. Read the low Z bound for ground contact."
            ),
            parameters=object_schema({
                "items": {"type": "array", "minItems": 1, "maxItems": MAX_APPLY_ITEMS, "items": _APPLY_ITEM,
                          "description": "The drafts to land together."},
                "draft_id": string_param("Single-draft form: a draft_id from prepare_forma_model."),
                "replace_draft_id": string_param("Single-draft form: an applied draft to update in place."),
                "location_m": _LOCATION,
            }),
            action="blender.scene.create",
            handler=self._apply,
            approval_title="Apply Forma model",
        ),))

    def handles(self, name: str) -> bool:
        return name in (PREPARE_FORMA_MODEL, APPLY_FORMA_MODEL)

    def marks_call_start(self, name: str) -> bool:
        return name == APPLY_FORMA_MODEL

    def ready(self) -> bool:
        return self._enabled() and forma_runtime.available() and not self._closed

    def get_openai_tools(self, session: Session) -> list[dict]:
        return [_PREPARE_SCHEMA, *self._apply_tools.get_openai_tools(session)] if self.ready() else []

    def call(
        self,
        session: Session,
        name: str,
        arguments_json: str,
        cancel: threading.Event,
        *,
        timeout: float | None = None,
    ) -> MCPToolResult:
        if not self.ready():
            return MCPToolResult("Forma needs the bundled CLI for this platform and enabled Blender scene tools.", is_error=True)
        try:
            arguments = json.loads(arguments_json)
        except ValueError:
            return MCPToolResult("Expected a JSON object for the Forma tool arguments.", is_error=True)
        if not isinstance(arguments, dict):
            return MCPToolResult("Expected a JSON object for the Forma tool arguments.", is_error=True)
        if name == APPLY_FORMA_MODEL:
            problem = self._check_apply(session, arguments)
            if problem:
                return MCPToolResult(problem, is_error=True)
            # A card may wait for the user meanwhile (full access shows none and goes on at once): the drafts'
            # boxes turn amber with "Go confirm" until they land.
            waiting = self._waiting_boxes(session, arguments)
            for placeholder_id in waiting:
                PLACEHOLDERS.set_build_status(placeholder_id, "waiting")
            try:
                return self._apply_tools.call(session, name, arguments_json, cancel, timeout=timeout)
            finally:
                for placeholder_id in waiting:
                    # Refused or not landed: the draft stays in this conversation and its box shows it again.
                    item = PLACEHOLDERS.get(placeholder_id)
                    if item is not None and item.ended < 0 and item.status == "waiting":
                        PLACEHOLDERS.set_build_status(placeholder_id, "draft")
        if name != PREPARE_FORMA_MODEL:
            return MCPToolResult(f"Unknown Forma tool: {name}", is_error=True)
        try:
            return self._prepare(session, arguments, cancel, timeout)
        except (forma_runtime.FormaError, UnicodeError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        except OSError:
            logger.exception("Could not stage a Forma draft")
            return MCPToolResult("Could not stage the Forma draft in local temporary storage.", is_error=True)

    # ------------------------------------------------------------------ prepare

    def _prepare(self, session: Session, arguments: JsonObject, cancel: threading.Event,
                 timeout: float | None) -> MCPToolResult:
        items, legacy = prepare_items(arguments)
        owner = _owner(session)
        with self._lock:
            if self._unsubscribe is None and any(item.placeholder_id or item.slot_id for item in items):
                self._unsubscribe = forma_runtime.pool().on_event(self._pool_event)
        for item in items:
            if item.placeholder_id:
                self._owned_placeholder(item.placeholder_id, owner)
        valid = project_context.capture_guard()
        epoch = project_context.owner_epoch()
        budget = min(_BIND_SECONDS, timeout) if timeout is not None else _BIND_SECONDS
        slots = tuple(dict.fromkeys(item.slot_id for item in items if item.slot_id))

        def bind() -> tuple[int, dict[str, JsonObject] | str]:
            uid = _scene_uid()
            found: dict[str, JsonObject] = {}
            for slot_id in slots:
                try:
                    found[slot_id] = scene_build.slot_draft_context(slot_id, owner)
                except ValueError as exc:
                    return uid, str(exc)
            return uid, found

        status, bound = self._runner.run(bind, cancel, budget, context_guard=valid)
        if status != STATUS_DONE or not isinstance(bound, tuple) or type(bound[0]) is not int:
            raise forma_runtime.FormaError("Could not bind the draft to the current Blender scene.")
        scene_uid, contexts = bound
        if isinstance(contexts, str):
            raise forma_runtime.FormaError(contexts)
        # A scene slot's draft moves the slot's own build placeholder.
        items = [replace(item, placeholder_id=str(contexts[item.slot_id].get("placeholder_id", "")))
                 if item.slot_id and not item.placeholder_id else item for item in items]
        folder = app_temp_dir("forma")
        folder.mkdir(parents=True, exist_ok=True)
        started: list[tuple[_PrepareItem, tempfile.TemporaryDirectory, forma_runtime.FormaJob | None, str, str]] = []
        try:
            for item in items:
                directory = tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True)
                body = item.script
                source = body
                problem = ""
                if item.slot_id:
                    units = {match.lower() for match in _UNITS.findall(body)}
                    if units - {"mm"}:
                        problem = ("A scene-slot draft works in millimetres: use units(\"mm\") with the slot_ and "
                                   "ref_ sizes.")
                    source = str(contexts[item.slot_id]["header"]) + body
                job = None
                if not problem:
                    try:
                        job = forma_runtime.submit(source, Path(directory.name), cancel, valid, owner=session.id,
                                                   label=item.name)
                    except forma_runtime.FormaError as exc:
                        problem = str(exc)
                if job is not None and item.placeholder_id:
                    with self._lock:
                        self._jobs[job.id] = item.placeholder_id
                    PLACEHOLDERS.heartbeat(item.placeholder_id, "running")
                started.append((item, directory, job, problem, source))
            return self._collect(session.id, epoch, scene_uid, started, contexts, cancel, valid, legacy)
        finally:
            with self._lock:
                for _item, _directory, job, _problem, _source in started:
                    if job is not None:
                        self._jobs.pop(job.id, None)
                kept = {id(draft.directory) for draft in self._drafts.values()}
            for _item, directory, _job, _problem, _source in started:
                if id(directory) not in kept:
                    directory.cleanup()

    def _collect(self, session_id: str, epoch: int, scene_uid: int, started: list, contexts: dict,
                 cancel: threading.Event, valid: Callable[[], bool], legacy: bool) -> MCPToolResult:
        entries: list[JsonObject] = []
        images: list[MCPImage] = []
        for index, (item, directory, job, problem, source) in enumerate(started):
            draft: _Draft | None = None
            warnings: list[str] = []
            if not problem and job is not None:
                try:
                    evaluation = job.result()
                    actual = {part.name for part in evaluation.parts}
                    if item.expected and actual != set(item.expected):
                        missing = ", ".join(sorted(set(item.expected) - actual)) or "none"
                        extra = ", ".join(sorted(actual - set(item.expected))) or "none"
                        raise forma_runtime.FormaError(
                            f"Draft parts differ from the plan. Missing: {missing}. Extra: {extra}. "
                            "Prefix construction meshes with an underscore and update their references. "
                            "Include every published mesh in expected_parts.")
                    context = contexts.get(item.slot_id, {}) if item.slot_id else {}
                    draft = _Draft(session_id, epoch, scene_uid, item.name, source, evaluation, directory,
                                   placeholder_id=item.placeholder_id, slot_id=item.slot_id, body=item.script,
                                   refs=dict(context.get("refs", {})))
                except forma_runtime.FormaError as exc:
                    problem = str(exc)
            if draft is None and item.slot_id:
                # Line numbers as the Agent wrote the script, without the slot header.
                problem = scene_build.shift_error_lines(problem, int(contexts[item.slot_id].get("header_lines", 0)))
            if draft is None:
                if item.placeholder_id:
                    PLACEHOLDERS.set_build_status(item.placeholder_id, "writing",
                                                  note=problem.partition("\n")[0][:160])
                if legacy:
                    raise forma_runtime.FormaError(problem)
                entries.append({"index": index, "name": item.name, "ok": False, "error": problem})
                continue
            if item.placeholder_id:
                current = PLACEHOLDERS.get(item.placeholder_id)
                if current is not None and len(current.dims) == 3:
                    warning = size_warning(draft.bounds_m, current.dims, "its build placeholder")
                    if warning:
                        warnings.append(warning)
            if item.slot_id:
                dims = contexts[item.slot_id].get("dims_m")
                if isinstance(dims, list) and len(dims) == 3:
                    warning = size_warning(draft.bounds_m, dims, "the slot's blockout")
                    if warning:
                        warnings.append(warning)
            draft.id = uuid4().hex
            with self._lock:
                if self._closed or cancel.is_set() or not valid():
                    raise forma_runtime.FormaError(_SCENE_CHANGED)
                self._retain(draft)
                number = sum(1 for other in self._drafts.values()
                             if item.placeholder_id and other.placeholder_id == item.placeholder_id)
            if item.placeholder_id:
                PLACEHOLDERS.set_build_status(item.placeholder_id, "draft", parts=part_boxes(draft),
                                              draft=number, note="")
            images.append(MCPImage(base64.b64encode(draft.evaluation.preview.read_bytes()).decode("ascii")))
            entries.append(_draft_entry(index, draft, warnings, len(images)))
        if legacy:
            entry = entries[0]
            text = {key: entry[key] for key in ("draft_id", "name", "unit", "parts", "diagnostics")}
            text["bounds_m"] = entry["bounds_m"]
            if "warnings" in entry:
                text["warnings"] = entry["warnings"]
            return MCPToolResult(json.dumps(text, ensure_ascii=False, separators=(",", ":")), images=images)
        failed = all(not entry["ok"] for entry in entries)
        return MCPToolResult(json.dumps({"drafts": entries}, ensure_ascii=False, separators=(",", ":")),
                             is_error=failed, images=images)

    def _retain(self, draft: _Draft) -> None:
        """Keep a draft; a conversation's oldest go beyond MAX_SESSION_DRAFTS, everyone's beyond _MAX_DRAFTS."""
        self._drafts[draft.id] = draft
        own = [key for key, other in self._drafts.items() if other.session_id == draft.session_id and not other.landing]
        for key in own[:max(0, len(own) - MAX_SESSION_DRAFTS)]:
            self._drafts.pop(key).directory.cleanup()
        spare = [key for key, other in self._drafts.items() if not other.landing]
        for key in spare[:max(0, len(self._drafts) - _MAX_DRAFTS)]:
            self._drafts.pop(key).directory.cleanup()

    def _pool_event(self, event: str, job: forma_runtime.FormaJob) -> None:
        with self._lock:
            placeholder_id = self._jobs.get(job.id)
        if placeholder_id and event == forma_runtime.EVENT_STARTED:
            PLACEHOLDERS.heartbeat(placeholder_id, "running")

    @staticmethod
    def _owned_placeholder(placeholder_id: str, owner: str) -> Placeholder:
        item = PLACEHOLDERS.get(placeholder_id)
        if item is None or not item.build or item.session_id != owner or item.ended >= 0:
            raise forma_runtime.FormaError(
                f"No working build placeholder {placeholder_id} in this conversation. Place one with "
                "place_build_placeholder, or leave placeholder_id out.")
        return item

    # ------------------------------------------------------------------ apply

    def _check_apply(self, session: Session, arguments: JsonObject) -> str:
        """Worker thread: the drafts and placeholders belong to this conversation."""
        try:
            items, _legacy = apply_items(arguments)
        except ValueError as exc:
            return str(exc)
        owner = _owner(session)
        with self._lock:
            for item in items:
                if self._owned_draft(item.draft_id, session.id) is None:
                    return f"No matching Forma draft {item.draft_id} in this conversation and project."
                if item.placeholder_id:
                    try:
                        self._owned_placeholder(item.placeholder_id, owner)
                    except forma_runtime.FormaError as exc:
                        return str(exc)
        return ""

    def _waiting_boxes(self, session: Session, arguments: JsonObject) -> tuple[str, ...]:
        """The working build placeholders the drafts of an apply call land on (as ``_landing_payload`` picks them)."""
        try:
            items, _legacy = apply_items(arguments)
        except ValueError:
            return ()
        found: list[str] = []
        with self._lock:
            for item in items:
                draft = self._owned_draft(item.draft_id, session.id)
                if draft is None:
                    continue
                slot_id = item.slot_id or (draft.slot_id if not item.placeholder_id and item.location is None else "")
                if slot_id:
                    box = PLACEHOLDERS.of_slot(slot_id)
                    placeholder_id = box.id if box is not None else ""
                else:
                    placeholder_id = item.placeholder_id or (
                        draft.placeholder_id if item.location is None and not item.replace_id else "")
                if placeholder_id and placeholder_id not in found:
                    found.append(placeholder_id)
        return tuple(found)

    def _owned_draft(self, draft_id: JsonValue, session_id: str) -> _Draft | None:
        draft = self._drafts.get(draft_id) if isinstance(draft_id, str) else None
        if draft is None or draft.session_id != session_id or draft.epoch != project_context.snapshot()[0]:
            return None
        return draft

    def _apply(self, arguments: JsonObject, context: ToolContext) -> ToolOutcome | DeferredJob[ToolOutcome]:
        try:
            items, legacy = apply_items(arguments)
        except ValueError as exc:
            return ToolOutcome.error(str(exc))
        scene, _view_layer = runtime.resolve_scene_and_view_layer()
        results: list[JsonObject | None] = [None] * len(items)
        tickets: list[tuple[int, LandingTicket]] = []
        guard = project_context.capture_guard()
        with self._lock:
            for index, item in enumerate(items):
                draft = self._owned_draft(item.draft_id, context.session_id)
                if draft is None or draft.scene_uid != scene.session_uid:
                    results[index] = {"index": index, "draft_id": item.draft_id, "ok": False, "error": _SCENE_CHANGED}
                    continue
                if draft.receipt is not None:
                    results[index] = self._landed_again(index, item.draft_id, draft, scene)
                    continue
                if draft.landing:
                    results[index] = {"index": index, "draft_id": item.draft_id, "ok": False,
                                      "error": "This draft is landing already."}
                    continue
                try:
                    kind, payload = self._landing_payload(item, draft, context.session_id)
                except ValueError as exc:
                    results[index] = {"index": index, "draft_id": item.draft_id, "ok": False, "error": str(exc)}
                    continue
                draft.landing = True
                ticket = LANDINGS.enqueue(kind, payload, owner=context.session_id, valid=guard,
                                          on_done=self._landed_callback(item, draft))
                tickets.append((index, ticket))

        def finish() -> ToolOutcome:
            for index, ticket in tickets:
                item = items[index]
                if ticket.ok and ticket.result is not None:
                    receipt = {key: value for key, value in ticket.result.items() if not key.startswith("_")}
                    results[index] = {"index": index, "draft_id": item.draft_id, "ok": True, **receipt}
                else:
                    error = ticket.error or ("The landing was withdrawn before it ran." if ticket.withdrawn
                                             else "The draft did not land.")
                    results[index] = {"index": index, "draft_id": item.draft_id, "ok": False, "error": error}
            return _apply_outcome([entry for entry in results if entry is not None], legacy)

        if not tickets:
            return finish()

        def check() -> ToolOutcome | None:
            return finish() if all(ticket.done for _index, ticket in tickets) else None

        def cleanup() -> None:
            # Stopped waiting: what has not landed yet stays out of the scene.
            for _index, ticket in tickets:
                LANDINGS.withdraw(ticket)

        return DeferredJob(check, _LANDING_SECONDS, cleanup)

    def _landed_again(self, index: int, draft_id: str, draft: _Draft, scene: Scene) -> JsonObject:
        receipt = draft.receipt or {}
        root = scene.objects.get(str(receipt.get("root", ""))) if "root" in receipt else None
        if "root" in receipt and (root is None or root.get("forma_draft_id") != draft_id):
            return {"index": index, "draft_id": draft_id, "ok": False,
                    "error": "This draft was already applied. Prepare a new draft to apply it again."}
        return {"index": index, "draft_id": draft_id, "ok": True, **receipt,
                "note": "This draft has already been applied."}

    def _landing_payload(self, item: _ApplyItem, draft: _Draft, session_id: str) -> tuple[str, JsonObject]:
        """Main thread, under the lock: what lands and how."""
        slot_id = item.slot_id or (draft.slot_id if not item.placeholder_id and item.location is None else "")
        if slot_id:
            if draft.slot_id != slot_id:
                raise ValueError("This draft was prepared for another scene slot; prepare it with this slot_id.")
            if not scene_build.owns_slot(slot_id, session_id):
                raise ValueError("This slot's scene build is no longer running; the draft stays in this conversation.")
            return "slot_version", scene_build.forma_version_payload(
                slot_id, path=str(draft.evaluation.glb), bounds_m=draft.bounds_m, name=draft.name,
                script=draft.body, refs=draft.refs, draft_id=draft.id, writer=session_id)
        scale = forma_runtime.METERS_PER_UNIT[draft.evaluation.unit]
        bounds = {part.name: [[value * scale for value in corner] for corner in (part.minimum, part.maximum)]
                  for part in draft.evaluation.parts}
        payload: JsonObject = {"path": str(draft.evaluation.glb), "name": draft.name, "script": draft.script,
                               "draft_id": draft.id, "bounds_m": bounds,
                               "location_m": list(item.location) if item.location is not None else None,
                               "replacement": None}
        if item.replace_id:
            previous = self._owned_draft(item.replace_id, session_id)
            if previous is None or previous.identity is None or previous.scene_uid != draft.scene_uid:
                raise ValueError("Choose an applied Forma draft from this conversation and scene.")
            payload["replacement"] = {**previous.identity, "draft_id": item.replace_id}
        placeholder_id = item.placeholder_id or (draft.placeholder_id if item.location is None
                                                 and not item.replace_id else "")
        placeholder = PLACEHOLDERS.get(placeholder_id) if placeholder_id else None
        if placeholder is not None and placeholder.dropped:
            raise ValueError("The user closed this draft's build placeholder: the draft stays in this conversation "
                             "and was not placed. Land it with location_m only if the user asks for it.")
        if placeholder is not None and placeholder.build and placeholder.ended < 0:
            payload["placement_m"] = placement_at(placeholder_matrix(placeholder), draft.bounds_m)
            payload["placeholder_id"] = placeholder_id
        return "forma_import", payload

    def _landed_callback(self, item: _ApplyItem, draft: _Draft) -> Callable[[LandingTicket], None]:
        def done(ticket: LandingTicket) -> None:
            # Main thread, right after the draft landed (or failed to).
            with self._lock:
                draft.landing = False
                if not ticket.ok or ticket.result is None:
                    return
                identity = ticket.result.get("_identity")
                draft.identity = identity if isinstance(identity, dict) else None
                draft.receipt = {key: value for key, value in ticket.result.items() if not key.startswith("_")}
            placeholder_id = str(ticket.payload.get("placeholder_id", ""))
            if placeholder_id:
                PLACEHOLDERS.set_build_status(placeholder_id, "landed")
                objects = ticket.result.get("objects")
                PLACEHOLDERS.landed(placeholder_id, tuple(str(name) for name in objects)
                                    if isinstance(objects, list) else ())
            draft.directory.cleanup()

        return done

    def clear_drafts(self) -> None:
        with self._lock:
            for draft in self._drafts.values():
                draft.directory.cleanup()
            self._drafts.clear()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            unsubscribe, self._unsubscribe = self._unsubscribe, None
        if unsubscribe is not None:
            unsubscribe()
        self.clear_drafts()
        forma_runtime.shutdown_pool()


def _owner(session: Session) -> str:
    """The conversation that owns placeholders: the root of a hero's conversation."""
    return str(session.root_session_id or "").strip() or str(session.id)


def _apply_outcome(results: list[JsonObject], legacy: bool) -> ToolOutcome:
    if legacy:
        entry = results[0]
        if not entry.get("ok"):
            return ToolOutcome.error(str(entry.get("error", "The draft did not land.")))
        receipt = {key: value for key, value in entry.items() if key not in {"index", "draft_id", "ok", "note"}}
        if "note" in entry:
            return ToolOutcome(data=receipt, text=str(entry["note"]))
        return ToolOutcome(data=receipt)
    failed = all(not entry.get("ok") for entry in results)
    data: JsonObject = {"results": results}
    if not failed:
        data["undo"] = "The drafts of this call landed together: one Undo takes them back."
    return ToolOutcome(data=data, is_error=failed)


__all__ = ["APPLY_FORMA_MODEL", "FormaTools", "MAX_APPLY_ITEMS", "MAX_PREPARE_ITEMS", "MAX_SESSION_DRAFTS",
           "PREPARE_FORMA_MODEL", "SIZE_TOLERANCE", "apply_items", "part_boxes", "placement_at", "prepare_items",
           "size_warning"]
