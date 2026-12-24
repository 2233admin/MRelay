"""One rigging confirmation for frozen scene models and history results."""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from threading import Event
from time import time
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ..account import Account
from ..account.task_query import VENDOR_TRIPO
from ..assets.paths import app_temp_dir
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..core.asset_origin import read_asset_origin
from ..core.exception import (
    StudioException, TranslatableExceptionMixin, TranslatableParameterValidationException,
)
from ..core.model_import import ModelImportError
from ..core.rig_request import PreparedRig, RIG_ACTION, RIG_ICON, RIG_TYPES
from ..core.source_locations import result_source_locations
from ..generation.service import GenerationService, MODEL_GENERATION
from ..gui.asset_drag_payload import AssetDragPayload
from ..gui.controls import Dropdown, dropdown_style
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from ..providers.tripo_rig_check import prepare_rig
from ..refinement.material_transfer import verify_original_model
from ..scene_actions.rig_placement import RigTarget, place_rig_result, rig_target
from ..scene_actions.rigify_convert import convert_to_rigify, is_tripo_biped
from ...i18n import _T
from ...logger import logger
from ...utils.asset_transfer import _source_object, temporary_mesh_snapshot

if TYPE_CHECKING:
    from ..account.session_scope import SessionScope
    from ..account.task_auth import TaskAuth
    from ..panels.app import AIStudio
    from ..scene_actions.models import SelectionSnapshot

_POPUP = "##TripoAutoRig"
_SOURCE_RETENTION = 7 * 24 * 60 * 60


@dataclass
class RigReview:
    label: str
    scope: SessionScope
    source_locations: list[dict]
    cancelled: Event
    check: Future[PreparedRig | None]
    prepared_input: PreparedRig | None = None
    rig_type: str = ""
    credits: int | float = 0
    error: str = ""
    # The scene mesh the result replaces in view once it arrives; None for a history card request.
    scene_target: RigTarget | None = None


def _message(error: Exception, fallback: str = "Could not prepare the model for rigging") -> str:
    if isinstance(error, TranslatableExceptionMixin):
        return error.format_message(_T)
    logger.warning("Automatic rigging failed (%s)", type(error).__name__)
    return _T(fallback)


def _provider_task(item: StudioHistoryItem, scope: SessionScope) -> str:
    if (
        item.scope == scope and item.task_type == VENDOR_TRIPO and item.is_success()
        and item.backend_task_id != item.task_id
        and item.spec.generation_type == MODEL_GENERATION and item.spec.action == "generate"
        and 0 < item.created_at and time() - item.created_at < _SOURCE_RETENTION
    ):
        return item.backend_task_id
    return ""


def _check_source(auth: TaskAuth, source_id: str, source_path: Path | None, cancelled: Event,
                  scratch: TemporaryDirectory[str] | None) -> PreparedRig | None:
    try:
        return prepare_rig(auth, source_id, source_path, cancelled)
    finally:
        if scratch is not None:
            scratch.cleanup()


class RigUI:
    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._dialog = ModalDialog(_POPUP, "##TripoAutoRigHeader")
        self._skeleton: Dropdown | None = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="InfHeartOSTripoRig")
        self._review: RigReview | None = None
        self._show_requested = False
        # Submitted scene requests, by task id, waiting for their rigged model.
        self._placements: dict[str, RigTarget] = {}
        StudioHistory.get_instance().result_ready_listeners.append(self._on_result_ready)

    def open_history(self, item: StudioHistoryItem) -> None:
        if self._review is not None:
            return
        try:
            if not item.is_success() or item.spec.action == RIG_ACTION:
                raise TranslatableParameterValidationException("Choose an unrigged model")
            auth, _ = GenerationService.get_instance().prepare_rig_submission()
            scope = self._scope(auth)
            source_id = _provider_task(item, scope)
            path = item.get_output_file_model()
            label = item.model or Path(path).stem
            self._start(auth, scope, label, result_source_locations(item.spec.source_locations, item.task_id),
                        source_id, Path(path) if path and not source_id else None)
        except (StudioException, RuntimeError, OSError, ValueError, ReferenceError) as error:
            self.app.push_error_message(_message(error))

    def open_scene(self, snapshot: SelectionSnapshot) -> None:
        if self._review is not None:
            return
        scratch = None
        try:
            context = self.app.context
            if (context.scene.as_pointer() != snapshot.scene_identity or context.mode != "OBJECT"
                    or len(snapshot.sources) != 1 or snapshot.sources[0].media_kind != "model"):
                raise TranslatableParameterValidationException("Select one unrigged mesh in Object Mode")
            self.app.scene_actions.service.validate_snapshot_source(snapshot)
            source = snapshot.sources[0]
            obj = _source_object(context, AssetDragPayload(source.media_kind, scene_object=source.name, asset_id=source.identity))
            if (obj.type != "MESH" or not obj.data.polygons or obj.find_armature() is not None
                    or any(child.type == "MESH" for child in obj.children_recursive)):
                raise TranslatableParameterValidationException("Select one unrigged mesh in Object Mode")

            auth, _ = GenerationService.get_instance().prepare_rig_submission()
            scope = self._scope(auth)
            source_id = ""
            origin = read_asset_origin(obj)
            if origin is not None and origin.task_id:
                original = StudioHistory.get_instance().find_by_task_id(origin.task_id, scope)
                if original is not None and (candidate := _provider_task(original, scope)):
                    try:
                        verify_original_model(context, obj, Path(original.get_output_file_model()), compare_imported_content=True)
                    except (OSError, RuntimeError, ValueError):
                        pass  # The current scene mesh owns the input when its original cannot be verified.
                    else:
                        source_id = candidate
            path = None
            if not source_id:
                temp_root = app_temp_dir("tripo_rig")
                temp_root.mkdir(parents=True, exist_ok=True)
                scratch = TemporaryDirectory(dir=temp_root)
                path = Path(scratch.name) / "source.glb"
                with temporary_mesh_snapshot(context, obj) as model:
                    copyfile(model, path)
            self._start(auth, scope, obj.name, snapshot.source_locations, source_id, path, scratch,
                        rig_target(context.scene, obj))
        except (StudioException, RuntimeError, OSError, ValueError, ReferenceError) as error:
            if scratch is not None:
                scratch.cleanup()
            self.app.push_error_message(_message(error))

    @staticmethod
    def _scope(auth: TaskAuth) -> SessionScope:
        if auth.scope is None:
            raise TranslatableParameterValidationException("Please sign in first")
        return auth.scope

    def _start(self, auth: TaskAuth, scope: SessionScope, label: str, locations: list[dict],
               source_id: str, path: Path | None, scratch: TemporaryDirectory[str] | None = None,
               target: RigTarget | None = None) -> None:
        cancelled = Event()
        check = self._executor.submit(_check_source, auth, source_id, path, cancelled, scratch)
        self._review = RigReview(label, scope, locations, cancelled, check, scene_target=target)
        self._show_requested = True

    def close(self) -> None:
        self._dismiss()
        self._placements.clear()
        listeners = StudioHistory.get_instance().result_ready_listeners
        if self._on_result_ready in listeners:
            listeners.remove(self._on_result_ready)
        self._executor.shutdown(wait=False)

    def _dismiss(self) -> None:
        if self._review is not None:
            self._review.cancelled.set()
            self._review = None
        self._show_requested = False

    def _accept(self, review: RigReview) -> None:
        prepared = review.prepared_input
        if prepared is None or not review.rig_type:
            return
        try:
            task = GenerationService.get_instance().submit_rig(prepared, review.rig_type, review.scope,
                                                               review.source_locations, review.credits)
            if review.scene_target is not None:
                self._placements[task.task_id] = review.scene_target
            self.app.push_success_message(_T("Automatic rigging submitted"))
        except (StudioException, RuntimeError, ValueError) as error:
            self.app.push_error_message(_message(error, "Could not submit automatic rigging"))

    def _on_result_ready(self, item: StudioHistoryItem) -> None:
        target = self._placements.pop(item.task_id, None)
        if target is not None and item.is_success():
            self.app.schedule_action(lambda context: self._place(context, item, target))

    def _place(self, context: bpy.types.Context, item: StudioHistoryItem, target: RigTarget) -> None:
        try:
            if not place_rig_result(context, item, target):
                return
        except (ModelImportError, RuntimeError, OSError, ReferenceError, ValueError) as error:
            logger.warning("Cannot place the rigged model (%s): %s", type(error).__name__, error)
            self.app.push_error_message(_T("Could not place the rigged model; drag it from history instead"))
            return
        armature = context.view_layer.objects.active
        if armature is None or not is_tripo_biped(armature):
            self.app.push_success_message(_T("The rigged model replaced its source in the scene"))
            return
        # A biped result becomes a Rigify control rig at once; undo returns to the automatic rig.
        host = self.app.context
        try:
            with bpy.context.temp_override(window=host.window, area=host.area, region=host.region):
                convert_to_rigify(bpy.context, armature)
                bpy.ops.ed.undo_push(message="Convert to Rigify")
            self.app.push_success_message(_T("The rigged model replaced its source as a Rigify rig"))
        except TranslatableParameterValidationException as error:
            self.app.push_error_message(error.format_message(_T))
        except (RuntimeError, ReferenceError, ValueError, KeyError):
            logger.exception("Convert to Rigify failed")
            self.app.push_error_message(_T("Could not convert to a Rigify rig"))

    def _update_review(self, review: RigReview) -> None:
        if review.scope != Account.get_instance().session_scope:
            review.cancelled.set()
            review.prepared_input = None
            review.error = "The generation account changed; review this request again"
        elif review.prepared_input is None and not review.error and review.check.done():
            try:
                review.prepared_input = review.check.result()
                if review.prepared_input is not None:
                    review.rig_type = review.prepared_input.recommended_type
                _, review.credits = GenerationService.get_instance().prepare_rig_submission()
            except Exception as error:
                review.prepared_input = None
                review.error = _message(error)

    def draw(self) -> None:
        review = self._review
        if review is None:
            return
        if self._show_requested:
            imgui.open_popup(_POPUP)
            self._show_requested = False
        elif not imgui.is_popup_open(_POPUP):
            self._dismiss()
            return
        self._update_review(review)

        dialog = self._dialog
        opened, closed = dialog.begin(self.app, "Automatic rigging", RIG_ICON, overlay=DialogOverlay("scene:tripo_rig"))
        try:
            if not opened:
                return
            imgui.text_wrapped(review.label)
            actions = (DialogAction("cancel", _T("Close" if review.error else "Cancel"), "##CancelTripoRig"),)
            if review.error:
                imgui.text_wrapped(_T(review.error))
            elif review.prepared_input is None:
                imgui.text_wrapped(_T("Checking this model for automatic rigging…"))
            else:
                self._draw_skeleton(review, review.prepared_input)
                imgui.text_wrapped(_T("Estimated cost: {credits} Tripo credits").format(credits=review.credits))
                actions += (DialogAction("submit", _T("Auto Rig"), "##SubmitTripoRig", tone="primary",
                                         enabled=bool(review.rig_type)),)
            choice = dialog.actions(actions)
            if closed or choice:
                imgui.close_current_popup()
                self._dismiss()
            if choice == "submit":
                self.app.schedule_action(lambda _context: self._accept(review))
        finally:
            dialog.end()

    def _draw_skeleton(self, review: RigReview, prepared: PreparedRig) -> None:
        if prepared.check_notice:
            imgui.text_wrapped(_T(prepared.check_notice))
        if prepared.recommended_type:
            name = _T(RIG_TYPES[prepared.recommended_type])
            imgui.text_wrapped(_T("Recommended skeleton: {name}").format(name=name))

        if self._skeleton is None:
            self._skeleton = Dropdown(dropdown_style(), "##TripoRigSkeleton")
        imgui.text_wrapped(_T("Skeleton type"))
        labels = [(key, _T(name)) for key, name in RIG_TYPES.items()]
        preview = _T(RIG_TYPES[review.rig_type]) if review.rig_type else _T("Choose a skeleton type")
        changed, value = self._skeleton.style(dropdown_style()).size(-1, self._dialog.px(36)).render(
            preview, labels, review.rig_type,
        )
        if changed and isinstance(value, str):
            review.rig_type = value
