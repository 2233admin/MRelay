"""``build_in_background_blender``: model with a Python script in a background Blender, then land the result.

(W08) The script runs in one of the resident background Blender processes (``agent/background_blender.py``) on an
empty factory file; whatever it puts into the ``Build`` collection is saved as a packed ``result.blend`` and lands in
the user's scene through the landing queue, one Undo step per wave:

* with ``placeholder_id``: as one assembly (a root empty over the build) where the build placeholder stands — its
  bottom centre on the box's, turned as the box is, at the size it was built (``blender_scene/background_import``);
* with ``slot_id``: as a new version of a scene-build slot whose route is "blender", at its exact size
  (``refinement/slot_landing``);
* with neither: as one assembly where the script built it.

The call asks like ``run_python`` (the card shows the script; full access asks nothing). The script's
``PROGRESS i/n`` lines beat the placeholder and fill its ring, and the build being alive beats it too, so a long build
never reads as quiet. Nothing here runs on Blender's main thread except the landing queue's check right before the
result lands (``_check_landing``) and its listener right after (``_listener``).
"""

from __future__ import annotations

import json
import math
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ....logger import logger
from ...assets.paths import app_temp_dir
from ...core.generation_placeholders import PLACEHOLDERS, matrix_dims, placeholder_matrix
from ...refinement import scene_build
from .. import background_blender, project_context
from ..background_blender import BlenderWorkerPool, BuildError, BuildJob, BuildResult
from ..mcp import MCPToolResult
from .blender_scene import journal_hooks
from .blender_scene.json_types import JsonObject, JsonValue
from .blender_scene.spec import ToolOutcome, integer_param, number_param, object_schema, string_param
from .call_identity import current_tool_call
from .call_markers import NOT_RECORDED, CallStarted, call_start_marker
from .demo_tools import call_speaker, speaker_actor
from .forma_tools import placement_at, size_warning
from .landing_queue import LANDINGS, LandingQueue, LandingTicket

if TYPE_CHECKING:
    from ..sessions import Session
    from .blender_dev_tools import ApprovalCallable

BUILD_IN_BACKGROUND_BLENDER = "build_in_background_blender"
# The approval card's title (translated where the card draws it, STUDIO_TCTX).
APPROVAL_TITLE = "Build in a background Blender"
# The landed collection and root take the build's name; Blender before 5.0 keeps at most 63 bytes of it.
NAME_BYTES = 60
MAX_SCRIPT_CHARS = 200_000
MAX_EXPECTED_OBJECTS = 100_000
# Mirrors blender_scene/background_import.OBJECT_MODE_NEEDED (that module imports bpy).
OBJECT_MODE_NEEDED = "Switch Blender to Object Mode to land the background build."
_KEYS = frozenset({"name", "script", "placeholder_id", "slot_id", "expected_objects", "timeout_s"})
_APPROVAL_TIMEOUT_SECONDS = 120.0
_APPROVAL_DETAIL_CHARS = 2000
# A finished build waits at most this long to land (the landing queue runs on Blender's main thread), Object Mode
# included.
LANDING_SECONDS = 120.0
# While Blender is outside Object Mode a finished build tries to land again this often.
MODE_RETRY_SECONDS = 1.0
_POLL_SECONDS = 0.1
# A landed (or refused) build's listener runs right after; the call waits at most this long for it.
_SETTLE_SECONDS = 5.0
# A running build beats its placeholder at least this often, so a script without PROGRESS lines never reads as quiet.
_BEAT_SECONDS = 5.0
_NOTE_CHARS = 160
_LOG_CHARS = 4000
_RECEIPT_NAMES = 24
_MAX_WARNINGS = 8
_ORIGIN_BOUNDS = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
_UNAVAILABLE = ("Background Blender builds are not available here; model with prepare_forma_model or run_python "
                "instead.")
_PROJECT_CHANGED = "The Blender project changed before this build landed; it was not placed."
_DROPPED = "The user closed this build's placeholder: the build was not placed."
_SLOT_ENDED = "This slot's scene build is no longer running; the background build was not placed."
# Build failures the Agent can fix by writing the script again; others stop the build (its placeholder turns red).
_RETRY_REASONS = frozenset({"failed", "timeout", "crashed", "stalled"})

_SCHEMA = {
    "type": "function",
    "function": {
        "name": BUILD_IN_BACKGROUND_BLENDER,
        "description": (
            "Model something with a Python script in a separate background Blender while the user keeps working; "
            "the result lands in the scene as one Undo step. The script starts from an empty file with bpy, "
            "mathutils, math, Matrix, Vector, Euler and Quaternion. Everything that should land must be in the "
            "collection named \"Build\" (the active collection, so bpy.ops adds go there; link objects made with "
            "bpy.data.objects.new to bpy.data.collections[\"Build\"]); apply or delete helper objects such as boolean "
            "cutters. Model in metres around the origin, standing on Z=0. Report progress with print(\"PROGRESS 3/10 "
            "walls\") or PROGRESS(3, 10, \"walls\"). With placeholder_id it lands where that build placeholder stands "
            "(its bottom centre on the box's, turned as the box is, at the size you built); with slot_id it lands as "
            "a new version of a scene slot whose route is blender, at its exact size; with neither it lands where "
            "the script built it."
        ),
        "parameters": object_schema({
            "name": string_param("Short name of what the script builds, as the user would say it."),
            "script": string_param("The Python script that builds the object into the \"Build\" collection."),
            "placeholder_id": string_param("Optional build placeholder (place_build_placeholder) to land in."),
            "slot_id": string_param("Optional scene slot, route blender, to land as its new version."),
            "expected_objects": integer_param("Optional number of objects the script puts into Build; another "
                                              "count fails the build.", minimum=1, maximum=MAX_EXPECTED_OBJECTS),
            "timeout_s": number_param("Seconds the script may run.", minimum=1,
                                      maximum=background_blender.MAX_TIMEOUT_SECONDS,
                                      default=background_blender.DEFAULT_TIMEOUT_SECONDS),
        }, required=("name", "script")),
    },
}


@dataclass(frozen=True)
class BuildRequest:
    """One validated call: what to build and where it lands."""

    name: str
    script: str
    placeholder_id: str = ""
    slot_id: str = ""
    expected: int | None = None
    timeout: float = background_blender.DEFAULT_TIMEOUT_SECONDS


@dataclass(frozen=True)
class _Target:
    """Where a build lands: a build placeholder, a scene slot (with its own placeholder) or the script's place."""

    placeholder_id: str = ""
    slot_id: str = ""
    # The slot's scene build stops its background build too.
    build_cancel: threading.Event | None = None


@dataclass(eq=False)
class _Landing:
    """A finished build on its way into the scene, and what the main thread found right before it landed."""

    session_id: str
    owner: str
    name: str
    target: _Target
    payload: JsonObject
    bounds_m: list[list[float]] | None
    guard: Callable[[], bool]
    marker: CallStarted | None
    speaker: dict
    actor: str
    arguments: str
    refusal: str = ""
    mode_wait: bool = False
    marked: bool = False
    reading: journal_hooks.ToolReading | None = None
    objects: tuple[str, ...] = field(default_factory=tuple)


def _short_name(name: str) -> str:
    encoded = name.encode("utf-8")
    if len(encoded) <= NAME_BYTES:
        return name
    return encoded[:NAME_BYTES].decode("utf-8", errors="ignore").rstrip()


def _identifier(value: JsonValue, name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string.")
    return value.strip()


def parse_request(arguments_json: str) -> BuildRequest:
    """The call's arguments, validated; ValueError says what is wrong in words the Agent can act on."""
    try:
        arguments = json.loads(arguments_json or "{}")
    except ValueError as exc:
        raise ValueError(f"Expected a JSON object: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ValueError("Expected a JSON object.")
    unknown = set(arguments) - _KEYS
    if unknown:
        raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}.")
    name = arguments.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a nonempty string.")
    script = arguments.get("script")
    if not isinstance(script, str) or not script.strip():
        raise ValueError("script must be a nonempty Python script.")
    if len(script) > MAX_SCRIPT_CHARS:
        raise ValueError(f"script must stay under {MAX_SCRIPT_CHARS} characters.")
    placeholder_id = _identifier(arguments.get("placeholder_id"), "placeholder_id")
    slot_id = _identifier(arguments.get("slot_id"), "slot_id")
    if placeholder_id and slot_id:
        raise ValueError("Give at most one of placeholder_id and slot_id: a slot lands in its own placeholder.")
    expected = arguments.get("expected_objects")
    if expected is not None and (type(expected) is not int or not 1 <= expected <= MAX_EXPECTED_OBJECTS):
        raise ValueError(f"expected_objects must be a whole number from 1 to {MAX_EXPECTED_OBJECTS}.")
    timeout = arguments.get("timeout_s", background_blender.DEFAULT_TIMEOUT_SECONDS)
    if (type(timeout) not in (int, float) or not math.isfinite(timeout)
            or not 1 <= timeout <= background_blender.MAX_TIMEOUT_SECONDS):
        raise ValueError(f"timeout_s must be a number of seconds from 1 to "
                         f"{background_blender.MAX_TIMEOUT_SECONDS:.0f}.")
    return BuildRequest(_short_name(name.strip()), script, placeholder_id, slot_id, expected, float(timeout))


def _owner(session: Session) -> str:
    """The conversation that owns placeholders and scene builds: the root of a hero's conversation."""
    return str(session.root_session_id or "").strip() or str(session.id)


def _object_mode() -> bool:
    """Main thread: whether Blender is in Object Mode, where a build can land (the executors' own check)."""
    import bpy  # Blender-only; the tool registry also loads outside Blender.

    return bpy.context.mode == "OBJECT"


def _bounds(value: JsonValue) -> list[list[float]] | None:
    if (isinstance(value, list) and len(value) == 2
            and all(isinstance(corner, list) and len(corner) == 3
                    and all(type(item) in (int, float) and math.isfinite(item) for item in corner)
                    for corner in value)):
        return [[round(float(item), 6) for item in corner] for corner in value]
    return None


def _failure_text(error: BuildError) -> str:
    """What the Agent reads for a build that produced nothing: the reason, then the traceback or the log's end."""
    message = str(error)
    if error.reason == "failed":
        message = f"The build script failed: {message}"
    elif error.reason == "stalled":
        message += (" It hung twice (no heartbeat and no CPU use), so both Blender processes were stopped. Split "
                    "the script into smaller steps or avoid the call it hung in.")
    elif error.reason == "timeout":
        message += (" Its Blender process was stopped and replaced; make the script lighter or give a longer "
                    f"timeout_s (at most {background_blender.MAX_TIMEOUT_SECONDS:.0f}).")
    log = error.log.strip()
    if log and error.reason in ("failed", "crashed", "not_started", "stalled"):
        message += "\n" + log[-_LOG_CHARS:]
    return message


class BackgroundBuildTools:
    """The ``build_in_background_blender`` tool: a router build provider.

    ``pool``, ``available``, ``object_mode`` and ``landings`` stand in for the process-wide worker pool, the Blender
    binary check, Blender's mode and the landing queue in tests.
    """

    def __init__(
        self,
        enabled: Callable[[], bool],
        approve: ApprovalCallable | None = None,
        *,
        pool: Callable[[], BlenderWorkerPool] = background_blender.pool,
        available: Callable[[], bool] = background_blender.available,
        object_mode: Callable[[], bool] = _object_mode,
        landings: LandingQueue = LANDINGS,
    ) -> None:
        self._enabled = enabled
        self._approval = approve
        self._pool = pool
        self._available = available
        self._object_mode = object_mode
        self._landings = landings
        self._lock = threading.Lock()
        self._closed = False
        # The stop events of the builds that run now: closing stops them.
        self._active: set[threading.Event] = set()

    # ------------------------------------------------------------------ provider

    def handles(self, name: str) -> bool:
        return name == BUILD_IN_BACKGROUND_BLENDER

    def marks_call_start(self, _name: str) -> bool:
        return False

    def ready(self) -> bool:
        return not self._closed and bool(self._enabled()) and self._available()

    def get_openai_tools(self, _session: Session) -> list[dict]:
        return [_SCHEMA] if self.ready() else []

    def close(self) -> None:
        """Stop every running build; nothing that has not landed yet lands."""
        with self._lock:
            self._closed = True
            stops = tuple(self._active)
        for stop in stops:
            stop.set()

    def call(self, session: Session, name: str, arguments_json: str, cancel: threading.Event, *,
             timeout: float | None = None) -> MCPToolResult:
        if name != BUILD_IN_BACKGROUND_BLENDER:
            return MCPToolResult(f"Unknown background build tool: {name}", is_error=True)
        if not self.ready():
            return MCPToolResult(_UNAVAILABLE, is_error=True)
        owner = _owner(session)
        try:
            request = parse_request(arguments_json)
            target = self._target(request, owner)
        except ValueError as exc:
            return MCPToolResult(str(exc), is_error=True)
        # Captured on this thread: the call's start marker, the file it belongs to and who asked.
        marker = call_start_marker()
        guard = project_context.capture_guard()
        speaker = call_speaker(session, current_tool_call())
        denied = self._approve(request, target, cancel, timeout)
        if denied is not None:
            return denied
        landing = _Landing(session.id, owner, request.name, target, {}, None, guard, marker, speaker,
                           speaker_actor(speaker), arguments_json)
        try:
            return self._run(request, landing, cancel)
        except OSError:
            logger.exception("Could not stage a background build")
            self._failed(target, "Could not stage the background build in local temporary storage.", retry=False)
            return MCPToolResult("Could not stage the background build in local temporary storage.", is_error=True)

    # ------------------------------------------------------------------ before the build

    @staticmethod
    def _target(request: BuildRequest, owner: str) -> _Target:
        """Where the build lands, checked on the worker thread: the slot or placeholder is this conversation's."""
        if request.slot_id:
            build, slot = scene_build.BUILDS.of_slot(request.slot_id)
            if build is None or slot is None or not scene_build.owns_slot(request.slot_id, owner):
                raise ValueError(f"Slot {request.slot_id} is not in a running scene build of this conversation; "
                                 "call start_scene_build first.")
            if slot.route != "blender":
                raise ValueError(f"{slot.name} is built along the {slot.route} route, not in a background Blender.")
            if slot.same_as:
                raise ValueError(f"{slot.name} is a copy: it lands as a linked copy once the slot it copies lands.")
            return _Target(slot.placeholder_id, slot.slot_id, build.cancel)
        if request.placeholder_id:
            item = PLACEHOLDERS.get(request.placeholder_id)
            if item is None or not item.build or item.session_id != owner or item.ended >= 0 or item.dropped:
                raise ValueError(f"No working build placeholder {request.placeholder_id} in this conversation. Place "
                                 "one with place_build_placeholder, or leave placeholder_id out.")
            return _Target(item.id)
        return _Target()

    def _approve(self, request: BuildRequest, target: _Target, cancel: threading.Event,
                 timeout: float | None) -> MCPToolResult | None:
        """Ask like run_python (the card shows the script); None lets the build run."""
        if self._approval is None:
            return None
        approval_timeout = _APPROVAL_TIMEOUT_SECONDS
        if timeout is not None:
            approval_timeout = min(approval_timeout, max(0.0, float(timeout)))
        if target.placeholder_id:
            # A card may wait for the user meanwhile (full access shows none and goes on at once).
            PLACEHOLDERS.set_build_status(target.placeholder_id, "waiting")
        try:
            self._approval({"action": "python.run", "title": APPROVAL_TITLE,
                            "detail": request.script[:_APPROVAL_DETAIL_CHARS], "diff": None},
                           cancel, approval_timeout)
        except RuntimeError as exc:
            self._failed(target, str(exc), retry=False)
            return MCPToolResult(str(exc), is_error=True)
        return None

    # ------------------------------------------------------------------ the build

    def _run(self, request: BuildRequest, landing: _Landing, cancel: threading.Event) -> MCPToolResult:
        target = landing.target
        folder = app_temp_dir("background_build")
        folder.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True)
        stop = threading.Event()
        with self._lock:
            closed = self._closed
            if not closed:
                self._active.add(stop)
        try:
            if closed:
                self._failed(target, _UNAVAILABLE, retry=False)
                return MCPToolResult(_UNAVAILABLE, is_error=True)
            if target.slot_id:
                scene_build.BUILDS.update(target.slot_id, state="running")
            if target.placeholder_id:
                PLACEHOLDERS.set_build_status(target.placeholder_id, "running", note="")
            try:
                job = self._pool().submit(
                    request.script, Path(directory.name), owner=landing.session_id, stop=stop, label=request.name,
                    timeout=request.timeout, expected=request.expected,
                    on_progress=lambda current, total, _note: self._progress(target, current, total),
                    heartbeat_root=landing.owner, heartbeat_actor=landing.actor)
                result = self._wait(job, target, cancel)
            except BuildError as exc:
                self._failed(target, str(exc), retry=exc.reason in _RETRY_REASONS)
                return MCPToolResult(_failure_text(exc), is_error=True)
            if request.expected is not None and result.objects != request.expected:
                problem = (f"The script put {result.objects} objects into Build; expected_objects is "
                           f"{request.expected}. Nothing was placed.")
                self._failed(target, problem, retry=True)
                return MCPToolResult(problem, is_error=True)
            return self._land(request, landing, result, cancel)
        finally:
            with self._lock:
                self._active.discard(stop)
            directory.cleanup()

    def _stop_reason(self, target: _Target, cancel: threading.Event) -> str:
        """Why a running build should stop now ("" while it may go on)."""
        if cancel.is_set():
            return "The background build was cancelled."
        if self._closed:
            return "Background Blender builds are shutting down with Blender."
        if target.build_cancel is not None and target.build_cancel.is_set():
            return "The scene build was stopped; its background build stopped with it."
        if target.placeholder_id and not target.slot_id:
            item = PLACEHOLDERS.get(target.placeholder_id)
            if item is not None and item.dropped:
                return "The user closed this build's placeholder: the build stopped and was not placed."
        return ""

    def _wait(self, job: BuildJob, target: _Target, cancel: threading.Event) -> BuildResult:
        """Wait for the build; a stop (the conversation, the scene build, a closed placeholder) ends it."""
        reason = ""
        beat = time.monotonic()
        while True:
            if not reason:
                reason = self._stop_reason(target, cancel)
                if reason:
                    job.cancel()
            try:
                return job.future.result(timeout=_POLL_SECONDS)
            except FutureTimeout:
                pass
            except BuildError as exc:
                if reason and exc.reason == "cancelled":
                    raise BuildError(reason, "cancelled", stopped=True) from exc
                raise
            now = time.monotonic()
            if target.placeholder_id and now - beat >= _BEAT_SECONDS:
                beat = now
                PLACEHOLDERS.heartbeat(target.placeholder_id, "running")

    @staticmethod
    def _progress(target: _Target, current: int, total: int) -> None:
        # The pool's thread: each PROGRESS line beats the placeholder and fills its ring.
        if not target.placeholder_id:
            return
        PLACEHOLDERS.heartbeat(target.placeholder_id, "running")
        PLACEHOLDERS.advance(target.placeholder_id, max(0.0, min(1.0, current / max(1, total))))

    @staticmethod
    def _failed(target: _Target, message: str, *, retry: bool) -> None:
        """A build that will not land: its placeholder asks for the script again (retry) or turns red; its slot
        follows (a failed slot counts as done, so a fixable failure leaves it being written)."""
        note = message.strip().partition("\n")[0][:_NOTE_CHARS]
        if target.placeholder_id:
            PLACEHOLDERS.set_build_status(target.placeholder_id, "writing" if retry else "dead", note=note)
        if target.slot_id:
            scene_build.BUILDS.update(target.slot_id, state="writing" if retry else "failed", note=note)

    # ------------------------------------------------------------------ landing

    def _land(self, request: BuildRequest, landing: _Landing, result: BuildResult,
              cancel: threading.Event) -> MCPToolResult:
        target = landing.target
        landing.bounds_m = result.bounds_m
        warnings = list(result.warnings[:_MAX_WARNINGS])
        if target.slot_id:
            kind = "slot_version"
            landing.payload = scene_build.version_payload(
                target.slot_id, route="blender", path=str(result.path), name=request.name,
                writer=landing.session_id, script=request.script, bounds_m=result.bounds_m)
            scene_build.BUILDS.update(target.slot_id, state="landing")
        else:
            kind = "background_build"
            landing.payload = {"name": request.name, "path": str(result.path), "placement_m": None,
                               "unit_m": result.unit_m, "placeholder_id": target.placeholder_id}
            item = PLACEHOLDERS.get(target.placeholder_id) if target.placeholder_id else None
            if item is not None:
                # Where the box stands now; the main thread moves it to where the box stands when it lands.
                matrix = placeholder_matrix(item)
                landing.payload["placement_m"] = placement_at(matrix, result.bounds_m or _ORIGIN_BOUNDS)
                if result.bounds_m is not None:
                    warning = size_warning(result.bounds_m, matrix_dims(matrix), "its build placeholder")
                    if warning:
                        warnings.append(warning)
        deadline = time.monotonic() + LANDING_SECONDS
        noted = False
        while True:
            landing.refusal, landing.mode_wait = "", False
            settled = threading.Event()
            ticket = self._landings.enqueue(kind, landing.payload, owner=landing.session_id,
                                            valid=self._checker(landing), on_done=self._listener(landing, settled))
            self._await(ticket, target, cancel, deadline)
            # The listener (the placeholder's end, the journal) has run before the call returns.
            settled.wait(_SETTLE_SECONDS)
            if ticket.withdrawn or not landing.mode_wait:
                break
            if not noted and target.placeholder_id:
                # Blender is outside Object Mode: the build waits for it, then lands.
                PLACEHOLDERS.set_build_status(target.placeholder_id, "running", note=OBJECT_MODE_NEEDED)
                noted = True
            if time.monotonic() >= deadline or self._pause(cancel, MODE_RETRY_SECONDS):
                break
        if ticket.ok and ticket.result is not None:
            return self._receipt(request, target, result, ticket.result, warnings)
        if not ticket.withdrawn and not landing.mode_wait:
            # It reached the main thread and was refused there, or the landing itself failed.
            problem = landing.refusal or ticket.error or "The background build did not land."
        elif cancel.is_set() or self._closed:
            problem = ("The background build finished, but the conversation stopped before it landed; it was not "
                       "placed.")
        elif landing.mode_wait:
            problem = (f"Blender stayed outside Object Mode for {LANDING_SECONDS:.0f} s, so the background build was "
                       "not placed. Ask the user to switch to Object Mode, then build it again.")
        else:
            problem = (f"The background build finished but could not land within {LANDING_SECONDS:.0f} s; it was "
                       "not placed.")
        self._failed(target, problem, retry=problem == NOT_RECORDED)
        return MCPToolResult(problem, is_error=True)

    def _await(self, ticket: LandingTicket, target: _Target, cancel: threading.Event, deadline: float) -> None:
        """Wait for one landing; a stop or the deadline takes it out of the queue unless it lands right now."""
        beat = time.monotonic()
        while not ticket.done:
            if (cancel.is_set() or self._closed or time.monotonic() >= deadline) and self._landings.withdraw(ticket):
                return
            time.sleep(_POLL_SECONDS)
            now = time.monotonic()
            if target.placeholder_id and now - beat >= _BEAT_SECONDS:
                beat = now
                PLACEHOLDERS.heartbeat(target.placeholder_id)

    @staticmethod
    def _pause(cancel: threading.Event, seconds: float) -> bool:
        """Wait ``seconds``; True when the conversation stopped meanwhile."""
        return cancel.wait(seconds)

    def _checker(self, landing: _Landing) -> Callable[[], bool]:
        def valid() -> bool:
            try:
                return self._check_landing(landing)
            except Exception:  # The landing queue calls this unguarded: a defect refuses this landing only.
                logger.exception("Could not check a background build before it landed")
                landing.refusal = "The background build could not be checked before it landed; it was not placed."
                return False
        return valid

    def _check_landing(self, landing: _Landing) -> bool:
        """Main thread, right before the build lands: still this file and conversation's, in Object Mode; where the
        placeholder stands now; the call's start recorded; the scene read for the journal."""
        if not landing.guard():
            landing.refusal = _PROJECT_CHANGED
            return False
        if not self._object_mode():
            landing.mode_wait = True
            return False
        target = landing.target
        if target.slot_id:
            if not scene_build.owns_slot(target.slot_id, landing.owner):
                landing.refusal = _SLOT_ENDED
                return False
        elif target.placeholder_id:
            item = PLACEHOLDERS.get(target.placeholder_id)
            if item is not None and item.dropped:
                landing.refusal = _DROPPED
                return False
            if item is not None and item.build and item.ended < 0:
                landing.payload["placement_m"] = placement_at(placeholder_matrix(item),
                                                              landing.bounds_m or _ORIGIN_BOUNDS)
        if landing.marker is not None and not landing.marked:
            if not landing.marker():
                landing.refusal = NOT_RECORDED
                return False
            landing.marked = True
        try:
            landing.reading = journal_hooks.before_tool(
                landing.session_id, BUILD_IN_BACKGROUND_BLENDER, {"name": landing.name}, actor=landing.actor,
                speaker=landing.speaker, arguments=landing.arguments)
        except Exception:  # The journal is a record; it never keeps a build out of the scene.
            logger.exception("The journal could not read the scene before a background build landed")
            landing.reading = None
        return True

    @staticmethod
    def _listener(landing: _Landing, settled: threading.Event) -> Callable[[LandingTicket], None]:
        def landed(ticket: LandingTicket) -> None:
            # Main thread, right after the build landed (or failed to); the waiting thread for a withdrawn one.
            try:
                if not ticket.ok or ticket.result is None:
                    return
                objects = ticket.result.get("objects")
                landing.objects = tuple(str(name) for name in objects) if isinstance(objects, list) else ()
                target = landing.target
                if target.placeholder_id and not target.slot_id:
                    # A slot's own landing settles its placeholder.
                    PLACEHOLDERS.set_build_status(target.placeholder_id, "landed")
                    PLACEHOLDERS.landed(target.placeholder_id, landing.objects)
                if landing.reading is not None:
                    journal_hooks.after_tool(landing.reading, ToolOutcome(data={"objects": list(landing.objects)}))
            finally:
                settled.set()
        return landed

    @staticmethod
    def _receipt(request: BuildRequest, target: _Target, result: BuildResult, landed: JsonObject,
                 warnings: list[str]) -> MCPToolResult:
        objects = landed.get("objects")
        names = [str(name) for name in objects] if isinstance(objects, list) else []
        receipt: JsonObject = {"name": request.name}
        if target.slot_id:
            receipt.update(slot_id=target.slot_id, version_id=str(landed.get("version_id", "")),
                           root=str(landed.get("name", "")))
        else:
            receipt.update(root=str(landed.get("root", "")), collection=str(landed.get("collection", "")))
            if target.placeholder_id:
                receipt["placeholder_id"] = target.placeholder_id
        receipt["objects"] = len(names)
        receipt["names"] = names[:_RECEIPT_NAMES]
        bounds = _bounds(landed.get("bounds_m"))
        if bounds is not None:
            receipt["bounds_m"] = bounds
        receipt["seconds"] = round(result.seconds, 2)
        if warnings:
            receipt["warnings"] = warnings[:_MAX_WARNINGS]
        return MCPToolResult(json.dumps(receipt, ensure_ascii=False, separators=(",", ":")))


__all__ = ["APPROVAL_TITLE", "BUILD_IN_BACKGROUND_BLENDER", "BackgroundBuildTools", "BuildRequest", "LANDING_SECONDS",
           "MODE_RETRY_SECONDS", "OBJECT_MODE_NEEDED", "parse_request"]
