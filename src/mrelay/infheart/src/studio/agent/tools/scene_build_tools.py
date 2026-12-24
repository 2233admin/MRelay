"""``start_scene_build`` and ``inspect_scene_build``: a whole image-to-scene space built at once (W10, W16).

The lead conversation of a space starts its build once its routes are settled. One call reads the space's slots on
Blender's main thread, gives every slot a route this host can take (the conversation's creation method decides the
slots the plan left open, D1), prices the generated slots at the model's real unit price and asks once (D11): a
full-access conversation starts within its budget without a card, and when the build costs more than the budget
allows the least important generated slots move to Forma first. Then the build's dashed placeholders go up where
each slot will land (D5), the generated slots start in batches of six (``slot_generation``) and the modeled slots
are shared between a crew of heroes (``scene_crew``, injected by the service so this module stays free of the
runtime package). The call returns at once with the build's id; ``inspect_scene_build`` reports each slot's state
and, on the main thread, the closing check's findings (W16: missing, floating, intersecting, off scale).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import replace

from ...core.generation_placeholders import PLACEHOLDERS
from ...generation import (
    GenerationApprovalError,
    GenerationApprovalManager,
    GenerationService,
    ModelGenerationRequest,
)
from ...generation.approval import SceneBuildApprovalDetails, SceneSlotLine
from ...generation.service import MODEL_GENERATION
from ....logger import logger
from ...permissions import PermissionMode, normalize_permission_mode
from ...refinement.scene_build import (
    BUILDS,
    BuildSlot,
    SceneBuild,
    SlotShape,
    build_plan,
    inspect_shapes,
    limit_generated,
    mark_slot,
    resolve_routes,
    slot_shapes,
    write_routes,
)
from ...refinement.slot_generation import crop_slot_reference, start_slot_generation
from ...refinement.slot_landing import stop_session_builds
from ...refinement.tool_scope import BUILD_SCOPE, INSPECT_BUILD_TOOL, SCENE_SCOPE, START_TOOL, is_scene_scope, scope
from .. import project_context
from ..creation_strategy import HOST as CREATION_HOST, normalize_mode
from ..mcp import MCPToolResult
from ..sessions import Session
from .blender_scene.spec import object_schema, string_param
from .main_thread import STATUS_DONE, MainThreadRunner

# Reading a space's slots and writing their routes is quick; a heavy file still answers within this.
_MAIN_SECONDS = 60.0
# The routes that stand in the scene as dashed placeholders while they are made.
_PLACED_ROUTES = ("forma", "blender", "generate")
_SCENE_ID = string_param("The scene_id that create_scene_from_reference returned for this conversation's space.")
_START_SCHEMA = {
    "type": "function",
    "function": {
        "name": START_TOOL,
        "description": (
            "Build the whole space at once after its routes are settled with edit_scene_slot_routes. One confirmation "
            "covers every generated slot at its real price; dashed placeholders show where each object lands. "
            "Generated slots start right away, and the Forma and background-Blender slots are shared between a crew "
            "of heroes that model them at the same time. Returns at once; follow the build with inspect_scene_build."
        ),
        "parameters": object_schema({"scene_id": _SCENE_ID}),
    },
}
_INSPECT_SCHEMA = {
    "type": "function",
    "function": {
        "name": INSPECT_BUILD_TOOL,
        "description": (
            "Report the space's scene build: each slot's route, state, hero and landed version, with the closing "
            "check's issues (missing, floating, intersects:<slot_id>, scale, rebuild). Fix an issue by modeling that "
            "slot again or by changing its route after the build ends."
        ),
        "parameters": object_schema({"scene_id": _SCENE_ID}),
    },
}

ModeOf = Callable[[Session], str]
CrewStarter = Callable[[SceneBuild, Session, threading.Event], list]


def _granted(slot: BuildSlot, final: SceneBuildApprovalDetails, downgraded: dict[str, str]) -> BuildSlot:
    """``slot`` on the route the build was granted: as planned, moved by the budget (reason "budget") or chosen on
    the card by the user (the plan's reason no longer applies). Fits stay only for Forma."""
    route = next((line.route for line in final.lines if line.slot_id == slot.slot_id), slot.route)
    if route == slot.route:
        return slot
    if downgraded.get(slot.slot_id) == route or downgraded.get(slot.same_as) == route:
        reason, code = slot.reason, "budget"
    else:
        reason, code = "", ""
    return replace(slot, route=route, reason=reason, reason_code=code,
                   fit_to=slot.fit_to if route == "forma" else ())


class BuildLedger:
    """What a build's generation batches spent, settled once on the build's single authorization.

    A reservation is settled (or released) once; a build that generates in several batches adds each batch's spend
    here and settles the sum when its last batch finishes. Thread safe: batches finish on their own threads.
    """

    def __init__(self, batches: int, close: Callable[[float], None]) -> None:
        self._lock = threading.Lock()
        self._open = max(0, int(batches))
        self._spent = 0.0
        self._close = close
        self._closed = False
        if self._open == 0:
            self._finish()

    @property
    def spent(self) -> float:
        with self._lock:
            return self._spent

    def add(self, spent: float) -> None:
        """One batch finished having submitted ``spent``; the last one closes the authorization."""
        with self._lock:
            self._spent += max(0.0, float(spent))
            self._open -= 1
            last = self._open <= 0
        if last:
            self._finish()

    def _finish(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            spent = self._spent
        self._close(spent)


class SceneBuildTools:
    """The scene build tools of an image-to-scene conversation (a lead starts; lead and heroes inspect)."""

    def __init__(
        self,
        *,
        generation: GenerationService | None = None,
        approval: GenerationApprovalManager | None = None,
        config=None,
        mode_of: ModeOf | None = None,
        crew: CrewStarter | None = None,
        main_thread: MainThreadRunner | None = None,
    ) -> None:
        self._generation = generation
        self._approval = approval
        self._config = config
        self._mode_of = mode_of
        self._crew = crew
        self._main = main_thread or MainThreadRunner()

    # ------------------------------------------------------------------ provider
    def handles(self, name: str) -> bool:
        return name in (START_TOOL, INSPECT_BUILD_TOOL)

    def marks_call_start(self, _name: str) -> bool:
        return False

    @staticmethod
    def offered(session: Session) -> bool:
        return is_scene_scope(session)

    def get_openai_tools(self, session: Session) -> list[dict]:
        value = scope(session) or {}
        if value.get("kind") == SCENE_SCOPE:
            return [_START_SCHEMA, _INSPECT_SCHEMA]
        if value.get("kind") == BUILD_SCOPE:
            return [_INSPECT_SCHEMA]
        return []

    def call(self, session: Session, name: str, arguments_json: str, cancel: threading.Event, *,
             timeout: float | None = None) -> MCPToolResult:
        del timeout
        if not self.handles(name):
            return MCPToolResult(f"Unknown scene build tool: {name}", is_error=True)
        if not self.offered(session):
            return MCPToolResult("Scene builds belong to image-to-scene conversations.", is_error=True)
        try:
            arguments = json.loads(arguments_json or "{}")
            if not isinstance(arguments, dict):
                raise ValueError("Expected a JSON object.")
            if name == START_TOOL:
                return self._start(session, arguments, cancel)
            return self._inspect(session, arguments, cancel)
        except (GenerationApprovalError, ValueError, RuntimeError) as exc:
            return MCPToolResult(str(exc), is_error=True)
        except Exception as exc:
            logger.exception("A scene build tool failed")
            return MCPToolResult(f"The scene build tool failed: {type(exc).__name__}: {exc}", is_error=True)

    # ------------------------------------------------------------------ services
    @property
    def generation(self) -> GenerationService:
        if self._generation is None:
            self._generation = GenerationService.get_instance()
        return self._generation

    @property
    def approval(self) -> GenerationApprovalManager:
        if self._approval is None:
            self._approval = GenerationApprovalManager.get_instance()
        return self._approval

    def _mode(self, session: Session) -> str:
        if self._mode_of is None:
            return "auto"
        try:
            return normalize_mode(self._mode_of(session) or "auto")
        except Exception:
            logger.exception("The conversation's creation method could not be read")
            return "auto"

    def _default_model(self) -> str:
        """The settings' default 3D model when the service offers it, else "" (the service's own default)."""
        if self._config is None:
            return ""
        try:
            preferred = self._config.generation_default_model(MODEL_GENERATION)
        except AttributeError:  # Lightweight test configs have no generation routing.
            return ""
        if not preferred:
            return ""
        try:
            models = self.generation.list_generation_models(MODEL_GENERATION)
        except Exception:
            return ""
        for model in models:
            if preferred in {model.get("model_key"), model.get("model_name")}:
                return str(model.get("model_name") or "")
        return ""

    def _quote(self) -> tuple[str, int | float | None, int | float | None]:
        """The 3D model a generated slot uses, its unit price and the balance; no price when generation is off."""
        model_name = self._default_model()
        try:
            return self.generation.estimate_model_credits(ModelGenerationRequest(model_name=model_name))
        except Exception as exc:
            logger.info("Scene build generation is unavailable: %s", exc)
            return model_name, None, None

    @staticmethod
    def _owner(session: Session) -> str:
        return str(session.root_session_id or "").strip() or str(session.id)

    @staticmethod
    def _permission_mode(session: Session) -> str:
        """The conversation's access level; Plan mode confirms each build unless the conversation has full access."""
        mode = str(session.permission_mode or "")
        if session.interaction_mode == "plan" and normalize_permission_mode(mode) is not PermissionMode.FULL:
            return ""
        return mode

    def _scene_id(self, session: Session, arguments: dict) -> str:
        unknown = set(arguments) - {"scene_id"}
        if unknown:
            raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}.")
        own = str((scope(session) or {}).get("scene_id", "") or "")
        given = arguments.get("scene_id", "")
        if not isinstance(given, str):
            raise ValueError("scene_id must be a string.")
        if given and own and given != own:
            raise ValueError("This conversation can only build its own space.")
        scene_id = given or own
        if not scene_id:
            raise ValueError("Create the space with create_scene_from_reference first.")
        return scene_id

    def _on_main(self, task: Callable[[], object], cancel: threading.Event, guard: Callable[[], bool]) -> object:
        status, payload = self._main.run(task, cancel, _MAIN_SECONDS, context_guard=guard)
        if status != STATUS_DONE:
            detail = payload if isinstance(payload, str) and payload else status
            raise RuntimeError(f"Blender did not finish the scene build step: {detail}")
        return payload

    # ------------------------------------------------------------------ start
    def _start(self, session: Session, arguments: dict, cancel: threading.Event) -> MCPToolResult:
        if (scope(session) or {}).get("kind") != SCENE_SCOPE:
            raise ValueError("Only the space's lead conversation starts its build.")
        scene_id = self._scene_id(session, arguments)
        running = BUILDS.for_scene(scene_id)
        if running is not None and running.running:
            raise ValueError("A scene build is already running in this space; inspect it or stop it first.")
        guard = project_context.capture_guard()
        scene_name, planned = self._on_main(lambda: build_plan(scene_id), cancel, guard)
        if not planned:
            raise ValueError("The space has no slots to build.")
        mode = self._mode(session)
        model_name, unit, available = self._quote()
        forma_ready = bool(CREATION_HOST.forma())
        blender_ready = bool(CREATION_HOST.blender())
        generate_ready = unit is not None and (available is None or available > 0)
        resolved = resolve_routes(planned, mode, forma_ready=forma_ready, generate_ready=generate_ready,
                                  blender_ready=blender_ready)
        # A slot that already landed keeps its route and version; the build leaves it as it is.
        resolved = tuple(
            replace(slot, route=before.route if before.route else slot.route, reason=before.reason,
                    reason_code=before.reason_code)
            if before.done else slot
            for before, slot in zip(planned, resolved))
        details = SceneBuildApprovalDetails(
            scene_name=scene_name, model_model=model_name, unit_credits=unit, available_credits=available,
            lines=tuple(SceneSlotLine(slot.slot_id, slot.name, slot.route, slot.priority, slot.same_as, slot.reason)
                        for slot in resolved if not slot.done),
        )

        # The slots the budget moved off generation (their reason reads "budget"), by slot: the route they took.
        downgraded: dict[str, str] = {}

        def downgrade(affordable: float) -> SceneBuildApprovalDetails:
            # The budget pays for this many generated slots; the least important others go to Forma first.
            if not unit:
                return details
            allowed = max(0, int(affordable // unit))
            chosen = {line.slot_id: line.route for line in details.lines}
            candidates = [replace(slot, route=chosen.get(slot.slot_id, slot.route))
                          for slot in resolved if not slot.done]
            limited = limit_generated(candidates, allowed, "budget", forma_ready=forma_ready,
                                      blender_ready=blender_ready)
            changed = {slot.slot_id: slot.route for slot, before in zip(limited, candidates)
                       if slot.route != before.route and not slot.same_as}
            downgraded.clear()
            downgraded.update(changed)
            return details.with_routes(changed) if changed else details

        owner = self._owner(session)
        authorization = None
        final = details
        if details.generated:
            authorization, final = self.approval.request_scene_build(
                details, cancel, session_id=owner, permission_mode=self._permission_mode(session),
                downgrade=downgrade)
        try:
            slots = tuple(slot if slot.done else _granted(slot, final, downgraded) for slot in resolved)
            build = BUILDS.begin(scene_id, scene_name, owner, slots)
        except Exception:
            if authorization is not None:
                self.approval.release(authorization)
            raise
        generating = False
        try:
            self._on_main(lambda: self._record(slots), cancel, guard)
            # The heroes start first: a modeled slot's placeholder takes its hero's color, and the heroes write
            # while the generated slots' references are cropped and priced.
            heroes = self._start_crew(build, session)
            placed = self._place(build, owner, guard)
            generating = True
            batches = self._generate(build, final, authorization, cancel, guard)
        except Exception:
            BUILDS.stop(build.id)
            if authorization is not None and not generating:
                self.approval.release(authorization)
            raise
        counts = final.route_counts()
        return MCPToolResult(json.dumps({
            "build_id": build.id,
            "scene_id": scene_id,
            "scene_name": scene_name,
            "slots": len(slots),
            "routes": counts,
            "landed_already": sum(1 for slot in slots if slot.done and slot.builds),
            "placeholders": placed,
            "generated": len(final.generated),
            "generation_batches": batches,
            "estimated_credits": final.estimated_credits,
            "available_credits": final.available_credits,
            "model": final.model_model,
            "heroes": heroes,
            "next": "Follow the build with inspect_scene_build; it lands slot by slot, one Undo step per wave.",
        }, ensure_ascii=False, separators=(",", ":")))

    @staticmethod
    def _record(slots: tuple[BuildSlot, ...]) -> None:
        """Main thread: every slot's route in the space; kept slots count as landed so the build can finish."""
        write_routes([slot for slot in slots if not slot.done])
        for slot in slots:
            if slot.done:
                continue
            if slot.route == "keep":
                BUILDS.update(slot.slot_id, state="landed")
            mark_slot(slot.slot_id, state="landed" if slot.route == "keep" else "pending", route=slot.route,
                      route_reason=slot.reason, route_code=slot.reason_code)

    @staticmethod
    def _place(build: SceneBuild, owner: str, guard: Callable[[], bool]) -> int:
        """A dashed placeholder where each slot the build makes lands; its id goes on the slot (the landing clears
        it). Copies land beside their original and need none."""
        placed = 0
        current = BUILDS.get(build.id)
        for slot in tuple((current or build).slots.values()):
            if slot.done or slot.same_as or slot.route not in _PLACED_ROUTES:
                continue
            if not all(side > 0. for side in slot.dims_m):
                continue
            try:
                # In the color of whoever makes it: its hero, else the lead (D5).
                item = PLACEHOLDERS.add_build(owner, slot.name, slot.dims_m, slot.location, slot.rotation_z,
                                              route=slot.route, actor=slot.writer, actor_name=slot.writer_name,
                                              slot_id=slot.slot_id, fixed=True, guard=guard)
            except ValueError:
                logger.exception("A scene build placeholder could not be placed")
                continue
            BUILDS.update(slot.slot_id, placeholder_id=item.id)
            placed += 1
        return placed

    def _generate(self, build: SceneBuild, final: SceneBuildApprovalDetails, authorization,
                  cancel: threading.Event, guard: Callable[[], bool]) -> int:
        if not final.generated:
            return 0
        service = self.generation
        model_name = final.model_model

        def capture(slot_id: str) -> str:
            return str(self._on_main(lambda: crop_slot_reference(slot_id), build.cancel, guard) or "")

        def prepare(_slot: BuildSlot, reference: str):
            return service.prepare_model_request(ModelGenerationRequest(image_path=reference, model_name=model_name))

        def close(spent: float) -> None:
            if authorization is None:
                return
            if spent > 0:
                self.approval.settle(authorization, spent)
            else:
                # No slot reached the model service (every reference or price failed): nothing to pay for.
                self.approval.release(authorization)

        # The batches start one by one; each adds its spend, and the ledger settles once all have finished.
        pending: list[float] = []
        ledger: list[BuildLedger] = []
        lock = threading.Lock()

        def settle(spent: float) -> None:
            with lock:
                if not ledger:
                    pending.append(spent)
                    return
            ledger[0].add(spent)

        batches = start_slot_generation(build, service=service, capture=capture, prepare=prepare, valid=guard,
                                        cancel=build.cancel, budget=final.estimated_credits, settle=settle)
        with lock:
            ledger.append(BuildLedger(len(batches), close))
            early = list(pending)
            pending.clear()
        for spent in early:
            ledger[0].add(spent)
        return len(batches)

    def _start_crew(self, build: SceneBuild, session: Session) -> list[dict] | str:
        """The crew for the modeled slots; a crew that cannot start leaves them to the lead (its message)."""
        if self._crew is None:
            BUILDS.crew_finished(build.id)
            return []
        try:
            members = self._crew(build, session, build.cancel)
        except Exception as exc:
            logger.exception("A scene build's crew could not start")
            BUILDS.crew_finished(build.id)
            return f"The heroes could not start ({exc}); model the Forma and background Blender slots yourself."
        return [{"name": member.name, "objects": list(member.parts)} for member in members]

    # ------------------------------------------------------------------ the service's hooks
    @staticmethod
    def stop_session(session_id: str) -> None:
        """The user stopped the conversation: its running build stops (generation and crew)."""
        stop_session_builds(session_id)

    @staticmethod
    def clear_builds() -> None:
        """Another file opens: the builds of the closing file are gone with it."""
        BUILDS.clear()

    # ------------------------------------------------------------------ inspect
    def _inspect(self, session: Session, arguments: dict, cancel: threading.Event) -> MCPToolResult:
        scene_id = self._scene_id(session, arguments)
        build = BUILDS.for_scene(scene_id)
        if build is None:
            return MCPToolResult(json.dumps({
                "scene_id": scene_id, "build": None,
                "note": "This space has no scene build yet. Start one with start_scene_build.",
            }, ensure_ascii=False, separators=(",", ":")))
        guard = project_context.capture_guard()
        shapes: list[SlotShape] | None
        try:
            shapes = self._on_main(lambda: slot_shapes(build), cancel, guard)
        except RuntimeError:
            logger.exception("The scene build's closing check could not read the scene")
            shapes = None
        issues = inspect_shapes(shapes) if shapes else {}
        counts = BUILDS.counts(build)
        slots = []
        for slot in tuple(build.slots.values()):
            entry: dict[str, object] = {"slot_id": slot.slot_id, "name": slot.name, "route": slot.route,
                                        "state": slot.state}
            if slot.writer_name:
                entry["hero"] = slot.writer_name
            if slot.version_id:
                entry["version_id"] = slot.version_id
            if slot.same_as:
                entry["copy_of"] = slot.same_as
            if slot.note:
                entry["note"] = slot.note
            if issues.get(slot.slot_id):
                entry["issues"] = issues[slot.slot_id]
            slots.append(entry)
        return MCPToolResult(json.dumps({
            "scene_id": scene_id,
            "build_id": build.id,
            "state": build.state,
            "landed": counts.landed,
            "total": counts.total,
            "routes": {"forma": list(counts.forma), "generate": list(counts.generate),
                       "blender": list(counts.blender)},
            "kept": counts.kept,
            "failed": counts.failed,
            "seconds": round(counts.seconds, 1),
            "credits": round(build.credits, 2),
            "checked": shapes is not None,
            "slots": slots,
        }, ensure_ascii=False, separators=(",", ":")))


__all__ = ["BuildLedger", "SceneBuildTools"]
