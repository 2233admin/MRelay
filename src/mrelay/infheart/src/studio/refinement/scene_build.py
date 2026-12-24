"""A scene build: every slot of an image-to-scene space made along its own route, at once ("一图整景").

``start_scene_build`` (agent/tools/scene_build_tools.py) reads the space's slots, settles each slot's route
(``resolve_routes``: forma, generate, blender or keep), asks the user once with the build card, then starts the
work: generated slots are submitted by the lead (``slot_generation.py``), modeled slots are shared among heroes
(``dispatch_plan.slot_shares``) who draft them in Forma or a background Blender, and every result lands as a new
version of its slot (``slot_landing.py``) through the landing queue, one Undo step per wave.

Sizes travel between routes, never meshes (D9): a Forma slot's draft starts with a header of its slot's size and the
sizes of the slots it fits to (``fit_to``), each measured from what landed or, before that, its blockout, in the
draft's own millimetres with the blockout's bottom centre at the origin. When a slot lands, the Forma slots fitted to
it whose sizes moved by more than REBUILD_SHARE run their script again with the new header (no Agent, no credits),
and the slots standing on it settle onto its real surface.

``SceneBuilds`` (BUILDS) keeps every running build: its slots' routes, writers and states, the counts the build HUD
shows and the stop signal. The registry is pure Python; the main-thread helpers below import Blender lazily, like
``image_scene.py``.
"""
from __future__ import annotations

import math
import re
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from uuid import uuid4

ROUTES = ("forma", "generate", "blender", "keep")
# Routes whose slots a writer models (Forma drafts or a background Blender script).
MODELED_ROUTES = ("forma", "blender")
# A slot's build: waiting for its writer, being written, running (a draft, a background script, a generation task),
# landing, landed; failed, kept (its blockout stays), stopped (the user stopped the build first).
SLOT_STATES = ("pending", "writing", "running", "landing", "landed", "failed", "kept", "stopped")
DONE_STATES = frozenset({"landed", "failed", "kept", "stopped"})
# At most this many generated slots per build (D14); the rest take a local route.
MAX_GENERATED = 24
# A crew has at most this many heroes; without a count from the demo menu, one per SLOTS_PER_HERO modeled slots.
MAX_CREW = 8
SLOTS_PER_HERO = 6
# A fitted Forma slot runs again when a size or place it was drafted for moved by more than this share (D10).
REBUILD_SHARE = 0.05
MAX_REBUILDS = 2
# A slot standing on another settles onto its real surface when the gap is larger than this (metres).
RESEAT_METRES = 0.01
# Closing checks: a gap under a slot above this is floating; an overlap above this share of the smaller box
# intersects; a result off its blockout by more than its route's share has the wrong scale.
FLOAT_METRES = 0.02
OVERLAP_SHARE = 0.05
SCALE_SHARES = {"generate": 0.25, "forma": 0.05, "blender": 0.05}
# The build HUD stays this long after the build finished.
HUD_LINGER_SECONDS = 120.0
# Why the build changed a slot's route itself (the card and HUD translate these).
REASON_CODES = ("limit", "budget", "unavailable")
_KEEP_BUILDS = 8
_FORMA_IDENT = re.compile(r"[^A-Za-z0-9_]")


@dataclass(frozen=True)
class BuildSlot:
    """One slot of a scene build.

    ``dims_m`` is its blockout's width, depth and height in its own axes; ``location`` the blockout's bottom
    centre and ``rotation_z`` its turn (degrees), where its placeholder stands. ``writer`` is the hero state id that
    models it ("" for the lead). ``refs`` are the fitted slots' sizes the landed draft used (mm: sx, sy, sz, x, y,
    z); ``script`` that draft without its header. ``matrix`` is the slot root's world matrix when the build started
    (the user moved it when it differs).
    """

    slot_id: str
    key: str
    name: str
    route: str
    reason: str = ""
    reason_code: str = ""
    same_as: str = ""
    fit_to: tuple[str, ...] = ()
    support: str = ""
    priority: int = 0
    parts: int = 1
    dims_m: tuple[float, float, float] = (0., 0., 0.)
    location: tuple[float, float, float] = (0., 0., 0.)
    rotation_z: float = 0.
    writer: str = ""
    writer_name: str = ""
    state: str = "pending"
    version_id: str = ""
    draft_id: str = ""
    placeholder_id: str = ""
    note: str = ""
    script: str = ""
    refs: dict[str, list[float]] = field(default_factory=dict)
    rebuilt: int = 0
    matrix: tuple[float, ...] = ()

    @property
    def done(self) -> bool:
        return self.state in DONE_STATES

    @property
    def builds(self) -> bool:
        """Whether this slot is made by the build (not kept)."""
        return self.route != "keep"


@dataclass(frozen=True)
class BuildCounts:
    """The build HUD's line: landed of all built slots, per route (landed, total), kept, failed."""

    landed: int
    total: int
    forma: tuple[int, int]
    generate: tuple[int, int]
    blender: tuple[int, int]
    kept: int
    failed: int
    seconds: float


@dataclass
class SceneBuild:
    """A running (or recently finished) scene build of one space."""

    id: str
    scene_id: str
    scene_name: str
    session_id: str
    slots: dict[str, BuildSlot]
    started: float
    # running, done, stopped, reverted (the user put every slot back to its blockout)
    state: str = "running"
    ended: float = -1.
    credits: float = 0.
    # The heroes building at once, by state id: their names.
    writers: dict[str, str] = field(default_factory=dict)
    crew_done: bool = True
    collapsed: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)

    @property
    def running(self) -> bool:
        return self.state == "running"


# ---------------------------------------------------------------------------- routes


def default_route(priority: int, mode: str, *, forma_ready: bool, generate_ready: bool, blender_ready: bool) -> str:
    """The route of a slot whose plan named none, by the conversation's creation method (W09).

    Structure (priority 0) keeps its blockout. "live" keeps everything for the Agent to edit in the scene;
    "generate" generates every key object; "forma" and "blender" model them; "auto" generates the objects that
    matter most (priority 2–3) and models the rest in Forma.
    """
    if priority <= 0 or mode == "live":
        return "keep"
    if mode == "generate":
        wanted = "generate"
    elif mode in ("forma", "blender"):
        wanted = mode
    else:
        wanted = "generate" if priority >= 2 else "forma"
    return fallback_route(wanted, forma_ready=forma_ready, generate_ready=generate_ready,
                          blender_ready=blender_ready)


def fallback_route(route: str, *, forma_ready: bool, generate_ready: bool, blender_ready: bool) -> str:
    """``route`` if this host and conversation can take it, else the next local one (keep at the end)."""
    ready = {"forma": forma_ready, "generate": generate_ready, "blender": blender_ready, "keep": True}
    order = {"generate": ("generate", "forma", "blender", "keep"), "forma": ("forma", "blender", "keep"),
             "blender": ("blender", "forma", "keep"), "keep": ("keep",)}
    return next(choice for choice in order.get(route, ("keep",)) if ready[choice])


def _swap(slot: BuildSlot, route: str, code: str) -> BuildSlot:
    return replace(slot, route=route, reason_code=code, fit_to=slot.fit_to if route == "forma" else ())


def resolve_routes(slots: Sequence[BuildSlot], mode: str, *, forma_ready: bool, generate_ready: bool,
                   blender_ready: bool, generation_limit: int = MAX_GENERATED) -> tuple[BuildSlot, ...]:
    """Every slot with a route this host can take: unnamed routes by ``default_route``, unavailable ones to the
    next local route, copies (``same_as``) on their original's route, fits only for Forma, and at most
    ``generation_limit`` generated slots (the least important change first)."""
    ready = dict(forma_ready=forma_ready, generate_ready=generate_ready, blender_ready=blender_ready)
    result: list[BuildSlot] = []
    for slot in slots:
        if slot.route not in ROUTES:
            slot = replace(slot, route=default_route(slot.priority, mode, **ready))
        route = fallback_route(slot.route, **ready)
        result.append(slot if route == slot.route else _swap(slot, route, "unavailable"))
    by_id = {slot.slot_id: slot for slot in result}
    result = [replace(slot, route=by_id[slot.same_as].route) if slot.same_as in by_id else
              replace(slot, same_as="") for slot in result]
    result = [slot if slot.route == "forma" or not slot.fit_to else replace(slot, fit_to=()) for slot in result]
    return limit_generated(result, generation_limit, "limit", forma_ready=forma_ready, blender_ready=blender_ready)


def submitted(slots: Iterable[BuildSlot], route: str) -> list[BuildSlot]:
    """The slots of ``route`` that are made themselves (a copy lands from its original)."""
    return [slot for slot in slots if slot.route == route and not slot.same_as and slot.state not in DONE_STATES]


def limit_generated(slots: Sequence[BuildSlot], allowed: int, code: str, *, forma_ready: bool,
                    blender_ready: bool) -> tuple[BuildSlot, ...]:
    """At most ``allowed`` generated slots: beyond that, the least important (then the last) ones and their copies
    change to Forma, a background Blender or their blockout, with ``code`` as the reason."""
    generated = submitted(slots, "generate")
    if len(generated) <= max(0, allowed):
        return tuple(slots)
    ranked = sorted(generated, key=lambda slot: (-slot.priority, slots.index(slot)))
    moved = {slot.slot_id for slot in ranked[max(0, allowed):]}
    route = fallback_route("forma", forma_ready=forma_ready, generate_ready=False, blender_ready=blender_ready)
    return tuple(_swap(slot, route, code) if slot.slot_id in moved or slot.same_as in moved else slot
                 for slot in slots)


def crew_size(modeled: int, requested: int = 0) -> int:
    """Heroes for ``modeled`` slots (D13): the demo menu's count when set, else one per SLOTS_PER_HERO, at most
    MAX_CREW, never more than there are slots."""
    if modeled <= 0:
        return 0
    wanted = requested if requested > 0 else math.ceil(modeled / SLOTS_PER_HERO)
    return max(1, min(MAX_CREW, wanted, modeled))


def workload(slot: BuildSlot) -> float:
    """How much writing a slot takes (shares are balanced by it): a background Blender script weighs more than a
    Forma draft, and more parts weigh more."""
    weight = {"forma": 1., "blender": 3.}.get(slot.route, 0.)
    return weight * (1. + min(max(slot.parts, 1), 20) / 10.)


def support_root(slot_id: str, supports: dict[str, str]) -> str:
    """The bottom of a slot's support chain (the table under the cup under the saucer)."""
    seen = {slot_id}
    while supports.get(slot_id) and supports[slot_id] not in seen:
        slot_id = supports[slot_id]
        seen.add(slot_id)
    return slot_id


# ---------------------------------------------------------------------------- Forma headers and envelopes


def ref_name(key: str) -> str:
    """The header name of a fitted slot: ``ref_<key>`` with only letters, digits and underscores."""
    return "ref_" + _FORMA_IDENT.sub("_", key)


def _number(value: float) -> str:
    text = f"{round(float(value), 2):.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def slot_header(name: str, dims_mm: Sequence[float], refs: Sequence[tuple[str, Sequence[float]]]) -> str:
    """The lines a slot's Forma draft starts with: millimetres, the slot's size and each fitted slot's size and
    centre (``ref_<key>_sx … _z``) with a helper box ``_ref_<key>`` for ``clearance()``; the blockout's bottom
    centre is the origin."""
    label = " ".join(str(name).split())[:60]
    lines = [f"# InfHeartOS scene slot: {label}. Millimetres; build with the bottom centre at the origin (z0=0).",
             'units("mm")', f"slot_sx = {_number(dims_mm[0])}", f"slot_sy = {_number(dims_mm[1])}",
             f"slot_sz = {_number(dims_mm[2])}"]
    for ident, values in refs:
        for axis, value in zip(("sx", "sy", "sz", "x", "y", "z"), values):
            lines.append(f"{ident}_{axis} = {_number(value)}")
        lines.append(f"_{ident} = box({ident}_sx, {ident}_sy, {ident}_sz, at=({ident}_x, {ident}_y, {ident}_z))")
    return "\n".join(lines) + "\n"


def header_lines(header: str) -> int:
    return header.count("\n")


def shift_error_lines(message: str, offset: int) -> str:
    """A Forma error's line numbers as the Agent wrote its script (without the slot header)."""
    if offset <= 0:
        return message
    return re.sub(r"\bline (\d+)", lambda match: f"line {max(1, int(match.group(1)) - offset)}", message)


Matrix4 = Sequence[Sequence[float]]


def _apply(matrix: Matrix4, point: Sequence[float]) -> tuple[float, float, float]:
    return tuple(sum(matrix[row][col] * point[col] for col in range(3)) + matrix[row][3] for row in range(3))


def rigid_inverse(matrix: Matrix4) -> list[list[float]]:
    """The inverse of a rotation-and-translation matrix (a slot's frame)."""
    rotation = [[matrix[col][row] for col in range(3)] for row in range(3)]
    translation = [-sum(rotation[row][col] * matrix[col][3] for col in range(3)) for row in range(3)]
    return [[*rotation[row], translation[row]] for row in range(3)] + [[0., 0., 0., 1.]]


def box_corners(low: Sequence[float], high: Sequence[float]) -> list[tuple[float, float, float]]:
    return [(x, y, z) for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])]


def envelope(corners_world: Sequence[Sequence[float]], frame_inverse: Matrix4,
             base: Sequence[float]) -> list[float]:
    """A fitted slot's box as a draft sees it: size and centre (mm) in the drafting slot's axes, from that slot's
    blockout bottom centre ``base`` (its frame's metres)."""
    local = [_apply(frame_inverse, point) for point in corners_world]
    low = [min(point[axis] for point in local) for axis in range(3)]
    high = [max(point[axis] for point in local) for axis in range(3)]
    size = [(high[axis] - low[axis]) * 1000. for axis in range(3)]
    centre = [((low[axis] + high[axis]) / 2. - base[axis]) * 1000. for axis in range(3)]
    return [round(value, 3) for value in (*size, *centre)]


def refs_moved(used: dict[str, list[float]], current: dict[str, list[float]], share: float = REBUILD_SHARE) -> bool:
    """Whether a fitted slot's size or centre moved by more than ``share`` of its size on any axis."""
    for slot_id, before in used.items():
        after = current.get(slot_id)
        if after is None or len(before) != 6 or len(after) != 6:
            continue
        for axis in range(3):
            scale = max(abs(before[axis]), 1.)
            if abs(after[axis] - before[axis]) > share * scale or abs(after[axis + 3] - before[axis + 3]) > share * scale:
                return True
    return False


# ---------------------------------------------------------------------------- closing checks


@dataclass(frozen=True)
class SlotShape:
    """What the closing check reads of a slot: its world box, the gap under it to whatever is below (None when
    unknown), how far its result is off its blockout (largest axis share, None before it landed) and how far its
    result's bottom rose above its blockout's (metres, None before it landed)."""

    slot_id: str
    name: str
    route: str
    state: str
    support: str
    low: tuple[float, float, float]
    high: tuple[float, float, float]
    gap: float | None = None
    scale_error: float | None = None
    rebuild_failed: bool = False
    # The slots this one is made to fit (a case around its cake, a lid on its box): their boxes may share space.
    fit_to: tuple[str, ...] = ()
    rise: float | None = None


def _volume(low: Sequence[float], high: Sequence[float]) -> float:
    return max(0., high[0] - low[0]) * max(0., high[1] - low[1]) * max(0., high[2] - low[2])


def inspect_shapes(shapes: Sequence[SlotShape]) -> dict[str, list[str]]:
    """Each slot's problems (W16):

    * ``missing``: a slot the build makes did not land;
    * ``floating``: a slot that stands on another (its support) is more than FLOAT_METRES above the surface under
      it; any other slot is floating when its result's bottom rose more than FLOAT_METRES above its blockout's,
      so what the plan hung in the air (a chandelier, a board on a wall) stays where it was put;
    * ``intersects:<slot_id>``: two boxes share more than OVERLAP_SHARE of the smaller one, at least one of them
      made by the build, apart from a slot and its support, a slot and what it is made to fit, and a slot resting
      into a thin one (a table on a rug: they share no more than FLOAT_METRES of height);
    * ``scale``: off its blockout beyond its route's share, unless its size follows the slots it fits;
    * ``rebuild``: the automatic re-run at the real size failed.
    """
    issues: dict[str, list[str]] = {shape.slot_id: [] for shape in shapes}
    for shape in shapes:
        found = issues[shape.slot_id]
        if shape.route != "keep" and shape.state != "landed":
            found.append("missing")
        if (shape.gap is not None and shape.gap > FLOAT_METRES if shape.support
                else shape.rise is not None and shape.rise > FLOAT_METRES):
            found.append("floating")
        limit = SCALE_SHARES.get(shape.route)
        if (limit is not None and shape.scale_error is not None and shape.scale_error > limit
                and not shape.fit_to):
            found.append("scale")
        if shape.rebuild_failed:
            found.append("rebuild")
    for index, first in enumerate(shapes):
        for second in shapes[index + 1:]:
            if (first.support == second.slot_id or second.support == first.slot_id
                    or second.slot_id in first.fit_to or first.slot_id in second.fit_to
                    or first.route == second.route == "keep"):
                continue
            low = [max(first.low[axis], second.low[axis]) for axis in range(3)]
            high = [min(first.high[axis], second.high[axis]) for axis in range(3)]
            if high[2] - low[2] <= FLOAT_METRES:
                continue
            shared = _volume(low, high)
            smaller = min(_volume(first.low, first.high), _volume(second.low, second.high))
            if smaller > 0. and shared > OVERLAP_SHARE * smaller:
                issues[first.slot_id].append("intersects:" + second.slot_id)
                issues[second.slot_id].append("intersects:" + first.slot_id)
    return issues


# ---------------------------------------------------------------------------- the registry


class SceneBuilds:
    """Every scene build of this add-on session: thread safe; the HUD reads ``revision`` to redraw."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._lock = threading.RLock()
        self._builds: dict[str, SceneBuild] = {}
        self._clock = clock
        self._revision = 0

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def begin(self, scene_id: str, scene_name: str, session_id: str, slots: Sequence[BuildSlot]) -> SceneBuild:
        """A new build of the space; refused while another build of it runs."""
        with self._lock:
            if any(build.scene_id == scene_id and build.running for build in self._builds.values()):
                raise ValueError("A scene build is already running in this space; inspect it or stop it first.")
            for key in [key for key, build in self._builds.items() if build.scene_id == scene_id]:
                del self._builds[key]
            build = SceneBuild(uuid4().hex[:12], scene_id, scene_name, session_id,
                               {slot.slot_id: slot for slot in slots}, self._clock())
            self._builds[build.id] = build
            finished = [key for key, other in self._builds.items() if not other.running]
            for key in finished[:max(0, len(self._builds) - _KEEP_BUILDS)]:
                del self._builds[key]
            self._revision += 1
            self._settle(build)
            return build

    def get(self, build_id: str) -> SceneBuild | None:
        with self._lock:
            return self._builds.get(build_id)

    def for_scene(self, scene_id: str) -> SceneBuild | None:
        with self._lock:
            return next((build for build in reversed(tuple(self._builds.values())) if build.scene_id == scene_id),
                        None)

    def of_slot(self, slot_id: str) -> tuple[SceneBuild, BuildSlot] | tuple[None, None]:
        with self._lock:
            for build in reversed(tuple(self._builds.values())):
                slot = build.slots.get(slot_id)
                if slot is not None:
                    return build, slot
        return None, None

    def slot(self, slot_id: str) -> BuildSlot | None:
        return self.of_slot(slot_id)[1]

    def all(self) -> tuple[SceneBuild, ...]:
        with self._lock:
            return tuple(self._builds.values())

    def owns(self, slot_id: str, session_id: str) -> bool:
        """Whether ``session_id`` may build this slot now: the slot is in a running build of that conversation (its
        lead or root) or was given to that hero (its writer). Which slots a hero may draft is also checked by the
        hero's tool scope."""
        build, slot = self.of_slot(slot_id)
        return (bool(session_id) and build is not None and slot is not None and build.running
                and session_id in (build.session_id, slot.writer))

    def update(self, slot_id: str, **changes: object) -> BuildSlot | None:
        """Change a slot of its newest build; the build is done once every slot is and its crew finished."""
        state = changes.get("state")
        if state is not None and state not in SLOT_STATES:
            raise ValueError(f"Unknown scene build state: {state}")
        with self._lock:
            build, slot = self.of_slot(slot_id)
            if build is None or slot is None:
                return None
            if slot.state == "stopped" and state not in (None, "landed"):
                return slot
            current = replace(slot, **changes)
            build.slots[slot_id] = current
            self._revision += 1
            self._settle(build)
            return current

    def assign(self, build_id: str, writers: dict[str, tuple[str, tuple[str, ...]]]) -> None:
        """The crew: each hero state id with its name and slots."""
        with self._lock:
            build = self._builds.get(build_id)
            if build is None:
                return
            for writer, (name, slots) in writers.items():
                build.writers[writer] = name
                for slot_id in slots:
                    if slot_id in build.slots:
                        build.slots[slot_id] = replace(build.slots[slot_id], writer=writer, writer_name=name)
            build.crew_done = not writers
            self._revision += 1

    def crew_finished(self, build_id: str) -> None:
        with self._lock:
            build = self._builds.get(build_id)
            if build is not None:
                build.crew_done = True
                self._revision += 1
                self._settle(build)

    def add_credits(self, build_id: str, credits: float) -> None:
        with self._lock:
            build = self._builds.get(build_id)
            if build is not None:
                build.credits += float(credits)
                self._revision += 1

    def stop(self, build_id: str) -> bool:
        """Stop the build: its crew and generation stop; slots not landed yet are stopped."""
        with self._lock:
            build = self._builds.get(build_id)
            if build is None or not build.running:
                return False
            build.cancel.set()
            for slot_id, slot in tuple(build.slots.items()):
                if not slot.done:
                    build.slots[slot_id] = replace(slot, state="stopped")
            build.crew_done = True
            build.state, build.ended = "stopped", self._clock()
            self._revision += 1
            return True

    def stop_session(self, session_id: str) -> None:
        for build in self.all():
            if build.session_id == session_id and build.running:
                self.stop(build.id)

    def reverted(self, build_id: str) -> None:
        with self._lock:
            build = self._builds.get(build_id)
            if build is not None:
                build.cancel.set()
                build.state = "reverted"
                build.ended = self._clock()
                self._revision += 1

    def collapse(self, build_id: str, collapsed: bool = True) -> None:
        with self._lock:
            build = self._builds.get(build_id)
            if build is not None:
                build.collapsed = collapsed
                self._revision += 1

    def visible(self) -> tuple[SceneBuild, ...]:
        """The builds the HUD shows: running ones, and finished ones for HUD_LINGER_SECONDS."""
        now = self._clock()
        with self._lock:
            return tuple(build for build in self._builds.values()
                         if build.running or (build.ended >= 0 and now - build.ended < HUD_LINGER_SECONDS))

    def counts(self, build: SceneBuild) -> BuildCounts:
        with self._lock:
            slots = tuple(build.slots.values())
            end = build.ended if build.ended >= 0 else self._clock()

        def pair(route: str) -> tuple[int, int]:
            own = [slot for slot in slots if slot.route == route]
            return sum(1 for slot in own if slot.state == "landed"), len(own)

        built = [slot for slot in slots if slot.builds]
        return BuildCounts(sum(1 for slot in built if slot.state == "landed"), len(built), pair("forma"),
                           pair("generate"), pair("blender"), sum(1 for slot in slots if not slot.builds),
                           sum(1 for slot in built if slot.state in ("failed", "stopped")),
                           max(0., end - build.started))

    def clear(self) -> None:
        """Another file was opened: its builds are gone with it."""
        with self._lock:
            for build in self._builds.values():
                build.cancel.set()
            self._builds.clear()
            self._revision += 1

    def _settle(self, build: SceneBuild) -> None:
        if build.running and build.crew_done and all(slot.done for slot in build.slots.values()):
            build.state, build.ended = "done", self._clock()


BUILDS = SceneBuilds()


def owns_slot(slot_id: str, session_id: str) -> bool:
    """Whether the conversation ``session_id`` (or its root) builds this slot now; any thread."""
    return BUILDS.owns(slot_id, session_id)


def version_payload(slot_id: str, *, route: str, path: str, name: str, writer: str, script: str = "",
                    draft_id: str = "", refs: dict[str, list[float]] | None = None,
                    bounds_m: list[list[float]] | None = None, link_from: str = "", rebuilt: bool = False) -> dict:
    """The "slot_version" landing payload: the result lands as a new version of the slot, shown in its place.

    Generated models are fitted evenly into the blockout and turned to Blender's front; modeled ones keep their
    exact size and axes. Any thread."""
    if route not in ROUTES or route == "keep":
        raise ValueError(f"Unknown scene build route: {route}")
    _build, slot = BUILDS.of_slot(slot_id)
    return {"slot_id": slot_id, "route": route, "path": str(path), "name": str(name), "writer": str(writer),
            "script": str(script), "draft_id": str(draft_id), "refs": dict(refs or {}),
            "bounds_m": bounds_m, "placeholder_id": slot.placeholder_id if slot is not None else "",
            "fit": "uniform" if route == "generate" else "exact", "normalize": route == "generate",
            "link_from": str(link_from), "rebuilt": bool(rebuilt)}


def forma_version_payload(slot_id: str, *, path: str, bounds_m: list[list[float]], name: str, script: str,
                          refs: dict[str, list[float]], draft_id: str, writer: str) -> dict:
    """A verified Forma draft for a slot (``apply_forma_model`` with slot_id)."""
    return version_payload(slot_id, route="forma", path=path, name=name, writer=writer, script=script,
                           draft_id=draft_id, refs=refs, bounds_m=bounds_m)


# ---------------------------------------------------------------------------- main thread: slots in the scene


def _modules():
    from . import image_scene, versions
    return image_scene, versions


def _shown_record(root):
    """The shown version of a slot root (its record), or None while its blockout shows."""
    from ..spaces.identity import OBJECT_ID_PROP
    _image_scene, versions = _modules()
    identifier = root.get(OBJECT_ID_PROP, "")
    for record in reversed(versions.snapshot()):
        if record.get("mode") in ("preview", "apply") and identifier in record["target"].get("object_ids", ()):
            return record
    return None


def _record_objects(record):
    from ..spaces.identity import IDENTITIES, OBJECT_ID_PROP
    import bpy
    index = IDENTITIES.ensure(bpy.data.objects, OBJECT_ID_PROP)
    objects = [index.get(identifier) for identifier in record.get("candidate_ids", ())]
    return [obj for obj in objects if obj is not None]


def _blockout(root):
    from .eligibility import ANCHOR_PROP, VERSION_PROP
    return [obj for obj in (root, *root.children_recursive)
            if obj.type == "MESH" and not obj.get(VERSION_PROP) and not obj.get(ANCHOR_PROP)]


def slot_geometry(slot_id: str):
    """The slot root, its frame, the meshes it shows (its version's, else the blockout) and its shown version."""
    image_scene, versions = _modules()
    root, _record, scene = image_scene.resolve_slot(slot_id)
    record = _shown_record(root)
    meshes = [obj for obj in _record_objects(record) if obj.type == "MESH"] if record else _blockout(root)
    return root, versions._frame(root), meshes, record, scene


def _local_bounds(objects, frame):
    import bpy
    _image_scene, versions = _modules()
    return versions._bounds(objects, frame, bpy.context.evaluated_depsgraph_get())


def _world_corners(objects, frame):
    low, high = _local_bounds(objects, frame)
    return [tuple(frame @ _vector(point)) for point in box_corners(low, high)]


def _vector(point):
    from mathutils import Vector
    return Vector(point)


def _plain(matrix) -> list[list[float]]:
    return [list(row) for row in matrix]


def blockout_box(slot_id: str):
    """The slot's blockout box in its own frame: (low, high) metres, and its frame."""
    image_scene, versions = _modules()
    root, _record, _scene = image_scene.resolve_slot(slot_id)
    frame = versions._frame(root)
    return _local_bounds(_blockout(root), frame), frame, root


def current_refs(slot: BuildSlot) -> dict[str, list[float]]:
    """The sizes and centres (mm) of the slots ``slot`` fits to, as its draft would see them now."""
    (low, high), frame, _root = blockout_box(slot.slot_id)
    inverse = rigid_inverse(_plain(frame))
    base = ((low[0] + high[0]) / 2., (low[1] + high[1]) / 2., low[2])
    refs = {}
    for other in slot.fit_to:
        _other_root, other_frame, meshes, _shown, _scene = slot_geometry(other)
        refs[other] = envelope(_world_corners(meshes, other_frame), inverse, base)
    return refs


def _header_for(slot: BuildSlot, refs: dict[str, list[float]]) -> tuple[str, list[float]]:
    (low, high), _frame, _root = blockout_box(slot.slot_id)
    dims = [(high[axis] - low[axis]) for axis in range(3)]
    keys = {other.slot_id: other.key for other in _slots_of(slot.slot_id)}
    named = [(ref_name(keys.get(other, other[:8])), refs[other]) for other in slot.fit_to if other in refs]
    return slot_header(slot.name, [value * 1000. for value in dims], named), dims


def _slots_of(slot_id: str) -> tuple[BuildSlot, ...]:
    build, _slot = BUILDS.of_slot(slot_id)
    return tuple(build.slots.values()) if build is not None else ()


def slot_draft_context(slot_id: str, session_id: str) -> dict:
    """Main thread, for ``prepare_forma_model`` with slot_id: the header, the fitted sizes and the blockout size.
    ValueError when the slot is not this conversation's Forma slot in a running build."""
    from ..core.generation_placeholders import PLACEHOLDERS
    build, slot = BUILDS.of_slot(slot_id)
    if build is None or slot is None or not build.running:
        raise ValueError("This slot is not in a running scene build; call start_scene_build first.")
    if build.session_id != session_id:
        raise ValueError("This scene slot belongs to another conversation.")
    if slot.route != "forma":
        raise ValueError(f"{slot.name} is built along the {slot.route} route, not in Forma.")
    if slot.same_as:
        raise ValueError(f"{slot.name} is a copy: it lands as a linked copy once the slot it copies lands.")
    refs = current_refs(slot)
    header, dims = _header_for(slot, refs)
    BUILDS.update(slot_id, state="running")
    if slot.placeholder_id:
        PLACEHOLDERS.heartbeat(slot.placeholder_id, "running")
    return {"header": header, "refs": refs, "dims_m": [round(value, 6) for value in dims],
            "placeholder_id": slot.placeholder_id, "header_lines": header_lines(header)}


def measured_box(objects, frame):
    """A landed result's box in its slot's frame (metres)."""
    low, high = _local_bounds(objects, frame)
    return [list(low), list(high)]


def reseat(slot_id: str) -> float:
    """Settle a landed slot onto the real surface of the landed slot under it (its support): the version moves by
    the gap when it is larger than RESEAT_METRES and the user has not moved the slot since the build started.
    Returns the move in metres (0 when none)."""
    from mathutils import Matrix, Vector
    import bpy
    build, slot = BUILDS.of_slot(slot_id)
    if build is None or slot is None or not slot.support or slot.state != "landed":
        return 0.
    support = build.slots.get(slot.support)
    if support is None or support.state != "landed":
        return 0.
    root, _frame, meshes, record, _scene = slot_geometry(slot_id)
    if record is None or not meshes or _moved(root, slot):
        return 0.
    _support_root, _support_frame, surfaces, support_record, _support_scene = slot_geometry(slot.support)
    if support_record is None:
        return 0.
    points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box]
    low = Vector(tuple(min(point[axis] for point in points) for axis in range(3)))
    high = Vector(tuple(max(point[axis] for point in points) for axis in range(3)))
    rise = min((high.z - low.z) * .5, .25)
    origin = Vector(((low.x + high.x) / 2., (low.y + high.y) / 2., low.z + rise))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    best = None
    for obj in surfaces:
        if obj.type != "MESH":
            continue
        inverse = obj.matrix_world.inverted_safe()
        start = inverse @ origin
        direction = (inverse.to_3x3() @ Vector((0., 0., -1.))).normalized()
        hit, location, _normal, _index = obj.evaluated_get(depsgraph).ray_cast(start, direction)
        if hit:
            world = obj.matrix_world @ location
            if world.z <= origin.z + 1e-6 and (best is None or world.z > best):
                best = world.z
    if best is None or origin.z - best > rise + .5:
        return 0.
    shift = best - low.z
    if abs(shift) <= RESEAT_METRES:
        return 0.
    from .eligibility import ANCHOR_PROP
    anchor = next((obj for obj in _record_objects(record) if obj.get(ANCHOR_PROP)), None)
    if anchor is None:
        return 0.
    anchor.matrix_world = Matrix.Translation((0., 0., shift)) @ anchor.matrix_world
    return shift


def _moved(root, slot: BuildSlot) -> bool:
    if len(slot.matrix) != 16:
        return False
    now = [value for row in root.matrix_world for value in row]
    return any(abs(a - b) > 1e-4 for a, b in zip(now, slot.matrix))


def build_plan(scene_id: str) -> tuple[str, list[BuildSlot]]:
    """Main thread: the space's name and its slots as a build starts from them (routes as recorded, "" when the
    plan named none; slots that already landed keep their version)."""
    import bpy
    from ..spaces.identity import SCENE_ID_PROP, identity
    image_scene, versions = _modules()
    scene = next((item for item in bpy.data.scenes if identity(item, SCENE_ID_PROP) == scene_id), None)
    if scene is None:
        raise ValueError("The scene no longer exists")
    records = image_scene.list_scene_slots(scene_id)
    slots = []
    for record in records:
        root, _stored, _scene = image_scene.resolve_slot(record["slot_id"])
        frame = versions._frame(root)
        meshes = _blockout(root)
        low, high = _local_bounds(meshes, frame)
        bottom = frame @ _vector(((low[0] + high[0]) / 2., (low[1] + high[1]) / 2., low[2]))
        turn = math.degrees(frame.to_euler().z)
        build = record.get("build") if isinstance(record.get("build"), dict) else {}
        shown = _shown_record(root)
        landed = shown is not None and build.get("state") == "landed" and build.get("version_id") == shown["id"]
        route = record.get("route", "") if record.get("route", "") in ROUTES else ""
        slots.append(BuildSlot(
            record["slot_id"], str(record.get("key", "")), str(record.get("name", root.name)), route,
            reason=str(record.get("route_reason", "")), same_as=str(record.get("same_as_slot_id", "")),
            fit_to=tuple(str(item) for item in record.get("fit_to_slot_ids", ())),
            support=str(record.get("support_slot_id", "")), priority=int(record.get("refinement_priority", 0)),
            parts=max(1, len(meshes)), dims_m=tuple(float(high[axis] - low[axis]) for axis in range(3)),
            location=tuple(float(value) for value in bottom), rotation_z=turn,
            state="landed" if landed else "pending", version_id=shown["id"] if landed else "",
            matrix=tuple(value for row in root.matrix_world for value in row)))
    return scene.name, slots


def write_routes(slots: Sequence[BuildSlot]) -> None:
    """Main thread: record each slot's route and reason in the space (saved with the file)."""
    image_scene, _versions = _modules()
    for slot in slots:
        image_scene.update_slot(slot.slot_id, {"route": slot.route, "route_reason": slot.reason,
                                               "route_code": slot.reason_code})


def mark_slot(slot_id: str, **build: object) -> None:
    """Main thread: merge ``build`` into the slot's recorded build state."""
    image_scene, _versions = _modules()
    _root, record, _scene = image_scene.resolve_slot(slot_id)
    current = dict(record.get("build") or {})
    current.update(build)
    image_scene.update_slot(slot_id, {"build": current})


def slot_shapes(build: SceneBuild) -> list[SlotShape]:
    """Main thread: what the closing check reads of each slot of ``build``."""
    from mathutils import Vector
    import bpy
    depsgraph = bpy.context.evaluated_depsgraph_get()
    shapes = []
    boxes = {}
    for slot in build.slots.values():
        try:
            root, frame, meshes, record, _scene = slot_geometry(slot.slot_id)
        except ValueError:
            shapes.append(SlotShape(slot.slot_id, slot.name, slot.route, "failed", slot.support,
                                    (0., 0., 0.), (0., 0., 0.), fit_to=slot.fit_to))
            continue
        points = [obj.matrix_world @ Vector(corner) for obj in meshes for corner in obj.bound_box] or [
            root.matrix_world.translation]
        low = tuple(min(point[axis] for point in points) for axis in range(3))
        high = tuple(max(point[axis] for point in points) for axis in range(3))
        boxes[slot.slot_id] = (meshes, low, high)
        scale_error = rise = None
        if record is not None and slot.route != "keep":
            (block_low, block_high), _frame, _root = blockout_box(slot.slot_id)
            measured_low, measured_high = _local_bounds(meshes, frame)
            # A generated model fills its blockout evenly: a side far short of it means other proportions.
            scale_error = max(abs((measured_high[axis] - measured_low[axis]) - (block_high[axis] - block_low[axis]))
                              / max(block_high[axis] - block_low[axis], 1e-6) for axis in range(3))
            rise = measured_low[2] - block_low[2]
        shapes.append(SlotShape(slot.slot_id, slot.name, slot.route, slot.state, slot.support, low, high,
                                scale_error=scale_error, rebuild_failed=slot.note == "rebuild_failed",
                                fit_to=slot.fit_to, rise=rise))
    result = []
    for shape in shapes:
        entry = boxes.get(shape.slot_id)
        gap = None
        if entry is not None:
            meshes, low, high = entry
            below = _surface_below(((low[0] + high[0]) / 2., (low[1] + high[1]) / 2., low[2]),
                                   [obj for key, (others, _l, _h) in boxes.items() if key != shape.slot_id
                                    for obj in others], depsgraph)
            gap = low[2] - below if below is not None else (low[2] if low[2] > 0. else None)
        result.append(replace(shape, gap=gap))
    return result


def _surface_below(point, objects, depsgraph) -> float | None:
    from mathutils import Vector
    origin = Vector(point) + Vector((0., 0., .005))
    best = None
    for obj in objects:
        if obj.type != "MESH":
            continue
        inverse = obj.matrix_world.inverted_safe()
        direction = (inverse.to_3x3() @ Vector((0., 0., -1.))).normalized()
        hit, location, _normal, _index = obj.evaluated_get(depsgraph).ray_cast(inverse @ origin, direction)
        if hit:
            world = obj.matrix_world @ location
            if world.z <= origin.z and (best is None or world.z > best):
                best = world.z
    return best


__all__ = [
    "BUILDS", "BuildCounts", "BuildSlot", "DONE_STATES", "MAX_CREW", "MAX_GENERATED", "MODELED_ROUTES",
    "REASON_CODES", "ROUTES", "SLOT_STATES", "SceneBuild", "SceneBuilds", "SlotShape", "build_plan", "crew_size",
    "current_refs", "default_route", "envelope", "fallback_route", "forma_version_payload", "inspect_shapes",
    "limit_generated", "mark_slot", "owns_slot", "ref_name", "refs_moved", "reseat", "resolve_routes",
    "rigid_inverse", "shift_error_lines", "slot_draft_context", "slot_header", "slot_shapes", "submitted",
    "support_root", "version_payload", "workload", "write_routes",
]
