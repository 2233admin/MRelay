"""Generate the slots of a scene build that go along the generation route (W11).

Each generated slot gets one image-to-3D task whose reference is its region cropped from the space's original
image, or an isolated render of its blockout where no crop can be made, taken on Blender's main thread
(``crop_slot_reference``). Batches of at most ``SLOT_BATCH`` slots run on
``AssetBatch``'s own threads and land each finished model through the landing queue as the slot's new version:
``slot_landing.execute_slot_version`` fits it evenly into the blockout, turns it to Blender's front and keeps a
closed (×) placeholder out of the scene. A failure stays on its slot; the batch and the build carry on. All the
generated slots of one build share the build's single approval; their prices were quoted for exactly these slots.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence

from ...logger import logger
from ..agent.tools.asset_batches import AssetBatch, AssetRequest, Prepared, Snapshot
from ..agent.tools.landing_queue import LANDINGS, LandingQueue
from ..assets.paths import app_temp_dir
from . import scene_build
from .scene_build import BUILDS, BuildSlot, SceneBuild

# Matches the generation tools' MAX_BATCH_ASSETS: one approval covers the build's batches.
SLOT_BATCH = 6
# A landing runs within a frame or two; a queue this long means the build stopped underneath it.
_LANDING_SECONDS = 120.0


def generated_slots(build: SceneBuild) -> list[BuildSlot]:
    """The slots this build generates now, in plan order.

    Copies (``same_as``) are left out: they land as linked copies once the slot they copy lands.
    """
    return [slot for slot in build.slots.values()
            if slot.route == "generate" and not slot.done and not slot.same_as]


def crop_slot_reference(slot_id: str) -> str:
    """Main thread: the slot's image-to-3D reference, its region cropped from the space's original image.

    Like a single refinement, a slot whose crop is unavailable (no original image, a region too small) is shown by
    an isolated render of its blockout instead; "" when neither can be made (no viewport for the render).
    """
    import bpy
    from . import image_scene
    from ..local_references.discovery_capture import SceneReferenceError, capture_isolated_models
    try:
        return str(image_scene.crop_slot_reference(slot_id)["path"])
    except (ValueError, OSError, RuntimeError) as exc:
        logger.info("A scene slot's source crop is unavailable, so its blockout is rendered: %s", exc)
    if bpy.app.background:
        return ""
    _root, _frame, meshes, _version, _scene = scene_build.slot_geometry(slot_id)
    sources = tuple(obj for obj in meshes if obj.type == "MESH")
    if not sources:
        return ""
    directory = app_temp_dir("scene-build")
    directory.mkdir(parents=True, exist_ok=True)
    try:
        output, _view = capture_isolated_models(bpy.context, sources, directory)
    except SceneReferenceError as exc:
        logger.info("A scene slot's blockout could not be rendered: %s", exc)
        return ""
    return str(output)


def start_slot_generation(
    build: SceneBuild,
    *,
    service,
    capture: Callable[[str], str],
    prepare: Callable[[BuildSlot, str], Prepared],
    valid: Callable[[], bool],
    cancel: threading.Event,
    budget: float | None = None,
    settle: Callable[[float], None] | None = None,
    landing: LandingQueue = LANDINGS,
) -> list[AssetBatch]:
    """Start the build's generated slots in batches and return them; runs on the Agent's worker thread.

    ``capture(slot_id)`` renders the slot's reference on the main thread; ``prepare(slot, reference)`` prices and
    prepares its model; ``valid()`` is false once another Blender file was opened; ``settle(spent)`` closes the
    shared authorization. A slot whose reference or price fails is marked failed and left out of the batches.
    """
    prepared: list[tuple[BuildSlot, AssetRequest, Prepared]] = []
    for slot in generated_slots(build):
        if cancel.is_set():
            break
        try:
            reference = capture(slot.slot_id)
            if not reference:
                _fail_slot(slot, "Could not capture the reference image (needs an open 3D Viewport)")
                continue
            item = prepare(slot, reference)
        except Exception as exc:
            logger.exception("A generated slot could not be prepared")
            _fail_slot(slot, f"Could not get a price\n{exc}")
            continue
        prepared.append((slot, AssetRequest(
            name=slot.name,
            description=slot.name,
            reference=reference,
            size=max(slot.dims_m) if any(slot.dims_m) else None,
            location=slot.location,
            rotation_z=slot.rotation_z,
            collection="",
        ), item))
    batches: list[AssetBatch] = []
    for chunk in _chunks(prepared, SLOT_BATCH):
        batch = _batch(build, chunk, service=service, valid=valid, cancel=cancel, budget=budget,
                       settle=settle, landing=landing)
        batches.append(batch)
        try:
            batch.start(cancel)
        except Exception:
            logger.exception("A scene build's generation batch could not start")
            for slot, _request, _item in chunk:
                _fail_slot(slot, "The generation batch could not start")
    return batches


def _chunks(items: Sequence[tuple[BuildSlot, AssetRequest, Prepared]],
            size: int) -> list[list[tuple[BuildSlot, AssetRequest, Prepared]]]:
    return [list(items[start:start + size]) for start in range(0, len(items), size)]


def _batch(build: SceneBuild, chunk: list[tuple[BuildSlot, AssetRequest, Prepared]], *, service,
           valid: Callable[[], bool], cancel: threading.Event, budget: float | None,
           settle: Callable[[float], None] | None, landing: LandingQueue) -> AssetBatch:
    slots = [slot for slot, _request, _item in chunk]
    models = {index: item for index, (_slot, _request, item) in enumerate(chunk)}
    costs = [item.estimated_credits for _slot, _request, item in chunk]
    # What was approved for these slots is their quote; an unknown price lets the batch submit once without a cap.
    cap = None if budget is None or any(cost is None for cost in costs) else float(sum(costs))

    def commit(asset, snapshot: Snapshot) -> dict:
        index = batch.assets.index(asset)
        slot = slots[index]
        path = snapshot.get_model_path()
        if not path:
            raise RuntimeError("The model task ended without a local file")
        if not valid():
            raise RuntimeError("Another Blender file was opened; the model did not land")
        BUILDS.update(slot.slot_id, state="landing")
        ticket = landing.enqueue(
            "slot_version",
            scene_build.version_payload(slot.slot_id, route="generate", path=path, name=slot.name,
                                        writer=slot.writer),
            owner=build.session_id, valid=valid)
        deadline = time.monotonic() + _LANDING_SECONDS
        while not ticket.done:
            if cancel.is_set() or time.monotonic() >= deadline:
                landing.withdraw(ticket)
                raise RuntimeError("Timed out waiting to land")
            time.sleep(0.05)
        if not ticket.ok:
            raise RuntimeError(ticket.error or "The model could not land")
        result = ticket.result or {}
        return {"slot_id": slot.slot_id, "version_id": str(result.get("version_id", "")), "status": "landed"}

    def observe(index: int, stage: str, progress: float, error: str) -> None:
        slot = slots[index]
        if stage in {"queued", "image", "model"}:
            if slot.state == "pending":
                BUILDS.update(slot.slot_id, state="running")
                _placeholder(slot, "running")
            if stage == "model":
                _placeholder(slot, "running", note=f"{round(max(0.0, min(1.0, progress)) * 100)}%")
        elif stage == "placing":
            BUILDS.update(slot.slot_id, state="landing")
            _placeholder(slot, "checking")
        elif stage == "failed":
            _fail_slot(slot, error or "Generation failed")

    def settle_batch(spent: float) -> None:
        BUILDS.add_credits(build.id, spent)
        if settle is not None:
            try:
                settle(spent)
            except Exception:
                logger.exception("A scene build's generation cost could not be settled")

    batch = AssetBatch(
        service,
        [request for _slot, request, _item in chunk],
        images={},
        models=models,
        prepare_model=lambda _path: models[0],
        place=lambda _objects, _request: {},
        settle=settle_batch,
        file_unchanged=valid,
        budget=cap,
        session_id=build.session_id,
        observe=observe,
        commit=commit,
    )
    return batch


def _placeholder(slot: BuildSlot, status: str, *, note: str | None = None) -> None:
    from ..core.generation_placeholders import PLACEHOLDERS
    if not slot.placeholder_id:
        return
    try:
        PLACEHOLDERS.set_build_status(slot.placeholder_id, status, note=note)
    except ValueError:
        return


def _fail_slot(slot: BuildSlot, note: str) -> None:
    BUILDS.update(slot.slot_id, state="failed", note=note[:160])
    from ..core.generation_placeholders import PLACEHOLDERS
    if slot.placeholder_id:
        PLACEHOLDERS.set_build_status(slot.placeholder_id, "dead", note=note[:160])


__all__ = ["SLOT_BATCH", "crop_slot_reference", "generated_slots", "start_slot_generation"]
