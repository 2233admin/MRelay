"""Export selected library assets to a folder or a ZIP archive."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Thread
import time
from typing import TYPE_CHECKING

import bpy
from slimgui import imgui

from ..assets.export import (ExportItem, ExportResult, Progress, export_to_folder, export_to_zip,
                             zip_archive_path)
from ..gui.asset_browser_chrome import browser_popup_surface, draw_browser_button
from ..gui.material_symbols import material_icon
from ..ops import FileCallbackRegistry
from ...i18n import _T
from ...logger import logger
from ...timer import Timer

if TYPE_CHECKING:
    from .asset_browser import AssetBrowser

MENU_POPUP = "##AssetExportMenu"
_Operation = Callable[[tuple[ExportItem, ...], Progress], ExportResult]


class AssetExport:
    """Menu, file pickers and the background copy behind the browser's Export action."""

    def __init__(self, browser: AssetBrowser) -> None:
        self.browser = browser
        self._items: tuple[ExportItem, ...] = ()
        self._open_menu = False
        self._thread: Thread | None = None
        self.progress: tuple[int, int] = (0, 0)

    @property
    def running(self) -> bool:
        return self._thread is not None

    def request(self, keys: tuple[str, ...] | list[str]) -> None:
        """Offer "to folder" / "as ZIP" for the given asset keys."""
        if self.running:
            self.browser.app.push_warning_message(_T("An asset export is already running"))
            return
        rows = self.browser.resolve(keys)
        self._items = tuple(ExportItem(row.name, Path(row.path)) for row in rows if row.path)
        if self._items:
            self._open_menu = True

    def button_label(self) -> str:
        if not self.running:
            return _T("Export")
        done, total = self.progress
        return _T("Exporting {done} / {total}").format(done=done, total=total)

    def draw(self) -> None:
        if self._open_menu:
            imgui.open_popup(MENU_POPUP)
            self._open_menu = False
        with browser_popup_surface():
            if not imgui.begin_popup(MENU_POPUP):
                return
            try:
                if imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, repeat=False):
                    imgui.close_current_popup()
                unit = self.browser.unit
                width = 190 * unit
                imgui.text_disabled(_T("Export {count} assets").format(count=len(self._items)))
                if draw_browser_button("##ExportToFolder", _T("Export to folder"), width, unit=unit,
                                       icon="common/actions/open_folder", height=30):
                    imgui.close_current_popup()
                    self._pick_folder()
                self.browser._rect("export:folder")
                if draw_browser_button("##ExportAsZip", _T("Export as ZIP"), width, unit=unit,
                                       icon=material_icon("download"), height=30):
                    imgui.close_current_popup()
                    self._pick_archive()
                self.browser._rect("export:zip")
            finally:
                imgui.end_popup()

    def _pick_folder(self) -> None:
        callback_id = FileCallbackRegistry.register_callback(self._folder_chosen)
        if not callback_id:
            self.browser.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return

        def invoke(_context: bpy.types.Context) -> None:
            try:
                bpy.ops.bas.directory_selector("INVOKE_DEFAULT", callback_id=callback_id)
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Cannot open the asset export directory selector")
                self.browser.app.push_error_message(_T("Could not open the directory picker"))

        self.browser.app.schedule_action(invoke)

    def _pick_archive(self) -> None:
        callback_id = FileCallbackRegistry.register_callback(self._archive_chosen)
        if not callback_id:
            self.browser.app.push_error_message(_T("The file picker is busy. Close it and try again."))
            return
        name = time.strftime("InfHeartOS_Assets_%Y%m%d-%H%M%S.zip")

        def invoke(_context: bpy.types.Context) -> None:
            try:
                bpy.ops.bas.file_exporter("INVOKE_DEFAULT", callback_id=callback_id, filename_ext=".zip",
                                          filter_glob="*.zip", filepath=name)
            except Exception:
                FileCallbackRegistry.unregister_callback(callback_id)
                logger.exception("Cannot open the asset export file picker")
                self.browser.app.push_error_message(_T("Could not open the file picker"))

        self.browser.app.schedule_action(invoke)

    def _folder_chosen(self, directory: str) -> None:
        if directory.strip():
            target = Path(directory)
            self._start(lambda items, progress: export_to_folder(items, target, progress=progress))

    def _archive_chosen(self, path: str) -> None:
        if path.strip():
            target = zip_archive_path(Path(path))
            self._start(lambda items, progress: export_to_zip(items, target, progress=progress))

    def _start(self, operation: _Operation) -> None:
        if self.running or not self._items:
            return
        items, self._items = self._items, ()
        self._open_menu = False
        self.progress = (0, len(items))

        def report(done: int, total: int) -> None:
            self.progress = (done, total)

        def work() -> None:
            result: ExportResult | None = None
            error: Exception | None = None
            try:
                result = operation(items, report)
            except Exception as exc:
                logger.exception("Asset export failed")
                error = exc
            Timer.put(lambda: self._finish(result, error))

        self._thread = Thread(target=work, name="AssetExport", daemon=True)
        self._thread.start()

    def _finish(self, result: ExportResult | None, error: Exception | None) -> None:
        self._thread = None
        self.progress = (0, 0)
        app = self.browser.app
        if error is not None or result is None:
            app.push_error_message(_T("Asset export failed: {error}").format(error=error))
            return
        if result.cancelled:
            return
        if result.exported:
            app.push_success_message(_T("Exported {count} assets").format(count=result.exported))
        if result.missing:
            app.push_warning_message(_T("Skipped {count} assets whose files are missing").format(count=len(result.missing)))

