"""The heroes that model a scene build at once (W14, D13).

The build's modeled slots (Forma and background Blender routes) are split between the demo menu's hero count when
it is set, else one hero per ``SLOTS_PER_HERO`` slots, at most ``MAX_CREW``. Slots that stand on each other stay in
one share (a support tree is one hero's work), and shares are balanced by ``workload`` so a hero given a heavy
background Blender script gets fewer objects. Generated slots are not a hero's: their models come from the model
service (``slot_generation``).

Each hero is an ordinary subagent: it is spawned with its own conversation, bound to the build's scene and its
own slots before its first request shapes the tools it is offered (``bind_build_session``), and works with the
same Forma and Blender tools it would use in an ordinary chat. The stage bar lists the heroes through ``CREW``,
which also keeps each hero's objects out of the others' reach while the crew works.

All this runs on the Agent's worker thread; a watcher thread waits for the heroes, marks them done, stopped or
failed on the stage, and closes the build's crew so its support trees may be reseated.
"""

from __future__ import annotations

from collections.abc import Sequence
import threading

from ....i18n import _T
from ....i18n.translations.scene_build import CONTEXT as SCENE_BUILD_TCTX
from ....logger import logger
from ..sessions import Session
from ..visibility.crew import CREW, CrewMember
from ..visibility.demo import DEMO
from .dispatch_plan import SlotWork, slot_shares
from ...refinement.scene_build import BUILDS, MODELED_ROUTES, BuildSlot, SceneBuild, crew_size, support_root, workload
from ...refinement.tool_scope import bind_build_session

# How long one wait blocks before the watcher checks the build again.
_POLL_SECONDS = 30.0
# What the stage calls a hero while the share is also what it builds.
_HERO_ROUTES = {"forma": "用 Forma 脚本建模", "blender": "用后台 Blender 脚本建模"}
_SYSTEM_PROMPT = (
    "你是「整景建造」中的一位英雄：一个更大的场景正在被同时搭出来，你只负责分配给你的那几件物体。"
    "每一件都是一个已知尺寸的槽位，白模已摆在它的位置上。按槽位名与尺寸建模，不要移动、删除或修改白模，"
    "也不要碰其他英雄的物体。被支撑的物件要等它下面的物件落位后再做。做完用一两句话汇报；"
    "哪一件做不了就说明原因，不要用别的物体代替。"
)


def crew_slots(build: SceneBuild) -> list[BuildSlot]:
    """The slots the crew models: Forma and background Blender routes, not landed, copies left out."""
    return [slot for slot in build.slots.values()
            if slot.route in MODELED_ROUTES and not slot.done and not slot.same_as]


def start_crew(build: SceneBuild, *, coordinator, parent: Session, cancel: threading.Event) -> list[CrewMember]:
    """Spawn the build's heroes, assign their slots and list them on the stage; the Agent's worker thread.

    Returns the crew's members (empty when there is nothing to model). A hero that cannot be spawned cancels the
    heroes already started, so no half crew keeps working unlisted.
    """
    slots = crew_slots(build)
    heroes = crew_size(len(slots), requested=int(parent.demo_heroes or 0))
    if not slots or heroes <= 0:
        BUILDS.crew_finished(build.id)
        return []
    supports = {slot.slot_id: slot.support for slot in build.slots.values()}
    work = [SlotWork(slot.slot_id, support_root(slot.slot_id, supports), workload(slot)) for slot in slots]
    shares = slot_shares(work, heroes)
    by_id = {slot.slot_id: slot for slot in slots}

    members: list[CrewMember] = []
    started: list[str] = []
    writers: dict[str, tuple[str, tuple[str, ...]]] = {}
    try:
        for index, share in enumerate(shares, start=1):
            owned = tuple(slot_id for slot_id in share if slot_id in by_id)
            if not owned:
                continue
            name = _T("Hero {index}", SCENE_BUILD_TCTX).format(index=index)
            child = coordinator.spawn(
                parent,
                prompt=_hero_prompt(build, name, index, len(shares), [by_id[slot_id] for slot_id in owned]),
                task_name=_T("Scene build · {scene} · {hero}", SCENE_BUILD_TCTX).format(scene=build.scene_name,
                                                                                         hero=name),
                agent_system_prompt=_SYSTEM_PROMPT,
                configure=lambda session, owned=owned: bind_build_session(
                    session, build.scene_id, build.id, owned),
            )
            started.append(child.id)
            writers[child.id] = (name, owned)
            members.append(CrewMember(
                actor=child.id,
                name=name,
                parts=tuple(by_id[slot_id].name for slot_id in owned),
                label=_T("{count} objects", SCENE_BUILD_TCTX).format(count=len(owned)),
                spot=_share_spot([by_id[slot_id] for slot_id in owned]),
            ))
    except Exception:
        logger.exception("A scene build's crew could not be spawned")
        for agent_id in started:
            try:
                coordinator.cancel(agent_id, requester=parent)
            except Exception:
                logger.exception("A started scene build hero could not be cancelled")
        raise

    BUILDS.assign(build.id, writers)
    # Each hero takes its own pointer color in crew order; the lead ("") keeps its own (D5, W14).
    DEMO.seat(build.session_id, ("", *started))
    CREW.start(build.session_id, members)
    watcher = threading.Thread(target=_watch, args=(build, parent, coordinator, list(started)),
                               name=f"scene-crew-{build.id}", daemon=True)
    watcher.start()
    return members


def _hero_prompt(build: SceneBuild, name: str, index: int, count: int,
                 slots: Sequence[BuildSlot]) -> str:
    lines = [f"你是{name}，这次「{build.scene_name}」整景由 {count} 位英雄同时建模，你负责其中 {len(slots)} 件。"]
    if index == 1:
        lines.append("你是第一位英雄，别的英雄和你同时开工；谁的物件由工具范围区分，不要碰别人的。")
    lines.append("按下面的顺序逐件建模，先做没有被支撑的：")
    names = {slot.slot_id: slot.name for slot in build.slots.values()}
    for slot in slots:
        width, depth, height = slot.dims_m
        x, y, z = slot.location
        route = _HERO_ROUTES.get(slot.route, "建模")
        line = (f"- 「{slot.name}」：{_cm(width)} × {_cm(depth)} × {_cm(height)} 厘米，"
                f"底面中心 ({x:.2f}, {y:.2f}, {z:.2f}) 米，{route}")
        if slot.support:
            line += f"；它放在「{names.get(slot.support, slot.support)}」上，等那件落位后再做"
        if slot.parts > 1:
            line += f"；约 {slot.parts} 个零件"
        lines.append(line + "。")
    lines.append("Forma 路线的槽位：调用 Forma 建模工具时带上它的 slot_id，工具会按槽位尺寸和参考自动建模；"
                 "apply 时也带同一个 slot_id，模型会接进槽位。")
    lines.append("Blender 路线的槽位：按槽位的尺寸与位置写 Blender 脚本，完成后按工具说明落地。")
    lines.append("每一件做好后继续下一件；全部完成后用一两句话汇报做了哪些物件，做不了的说明原因。")
    return "\n".join(lines)


def _cm(value: float) -> str:
    return f"{round(float(value) * 100, 1):g}"


def _share_spot(slots: Sequence[BuildSlot]) -> tuple[float, float, float] | None:
    if not slots:
        return None
    count = float(len(slots))
    return (sum(slot.location[0] for slot in slots) / count,
            sum(slot.location[1] for slot in slots) / count,
            sum(slot.location[2] for slot in slots) / count)


def _watch(build: SceneBuild, parent: Session, coordinator, agent_ids: list[str]) -> None:
    """Wait for the build's heroes, then close its crew; runs on its own thread."""
    try:
        results = []
        while True:
            batch, timed_out, cancelled, interrupted = coordinator.wait(
                parent, agent_ids, _POLL_SECONDS, build.cancel)
            results = batch
            if cancelled or not (timed_out or interrupted):
                break
        if cancelled:
            for agent_id in agent_ids:
                try:
                    coordinator.cancel(agent_id, requester=parent)
                except Exception:
                    logger.exception("A scene build hero could not be cancelled")
        for result in results:
            CREW.set_status(build.session_id, result.agent_id, _stage_status(result.status),
                            result.error or result.result or "")
        BUILDS.crew_finished(build.id)
    except Exception:
        logger.exception("A scene build's crew watcher failed")
    finally:
        CREW.finish(build.session_id)


def _stage_status(status: str) -> str:
    if status == "completed":
        return "done"
    if status in ("cancelled", "interrupted"):
        return "stopped"
    return "failed"


__all__ = ["crew_slots", "start_crew"]
