"""Ask before editing an image larger than the editor holds, then edit a shrunk copy.

The editor keeps every layer at full resolution and supports at most
``MAX_EDIT_EDGE`` pixels per side. A bigger source opens nothing until the user
agrees to edit a copy whose longest side is shrunk to that limit. The copy lives
in the add-on cache and is keyed by the source file's identity, so reopening the
same file reuses it (and the draft made from it); the original file is never
changed.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import threading
from typing import TYPE_CHECKING, Callable

from slimgui import imgui

from ...i18n import _T
from ...logger import logger
from ...timer import Timer
from ...utils.image_processor import ImageProcessor
from ..assets.paths import app_cache_dir
from ..gui.dialog import DialogAction, DialogOverlay, ModalDialog
from .document_elements import MAX_EDIT_EDGE

if TYPE_CHECKING:
    from ..panels.app import AIStudio

_POPUP_ID = "##ImageEditOversizedSource"
_OVERLAY = DialogOverlay("image:oversized-source")
_CACHE_PURPOSE = "image_edit_downscaled"


@dataclass(frozen=True)
class OversizedOpen:
    """One refused open: the source, its size, and how to open the shrunk copy instead."""

    path: str
    width: int
    height: int
    reopen: Callable[[str], bool]


def exceeds_edit_edge(width: int, height: int) -> bool:
    return width > MAX_EDIT_EDGE or height > MAX_EDIT_EDGE


def downscaled_size(width: int, height: int) -> tuple[int, int]:
    """The shrunk copy's size; matches ``ImageProcessor.resize_by_max_dimension``."""
    if not exceeds_edit_edge(width, height):
        return width, height
    scale = MAX_EDIT_EDGE / max(width, height)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def downscaled_path(source: Path) -> Path:
    """Cache location of the shrunk copy; a changed source file gets a new copy."""
    resolved = source.resolve(strict=True)
    stat = resolved.stat()
    key = sha256(f"{resolved}|{stat.st_size}|{stat.st_mtime_ns}|{MAX_EDIT_EDGE}".encode()).hexdigest()[:32]
    return app_cache_dir(_CACHE_PURPOSE) / f"{key}.png"


def write_downscaled(source: Path) -> Path:
    """Write (or reuse) the shrunk PNG copy of ``source``; runs off the main thread."""
    destination = downscaled_path(source)
    if destination.is_file():
        size = ImageProcessor.get_image_size(str(destination))
        if size is not None and not exceeds_edit_edge(*size):
            return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    stage = destination.with_name(f".{destination.stem}.partial.png")
    try:
        if not ImageProcessor.resize_by_max_dimension(str(source), str(stage), MAX_EDIT_EDGE):
            raise OSError(f"Cannot shrink {source}")
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)
    return destination


class OversizedSourcePrompt:
    """The "shrink and edit?" confirmation and the background shrink it starts.

    The editor queues a request instead of opening; the studio draws this every
    frame at the root window level, whether or not the editor is visible.
    """

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.dialog = ModalDialog(_POPUP_ID, "##ImageEditOversizedSourceHeader")
        self._request: OversizedOpen | None = None
        self._popup_requested = False
        self._busy = False

    @property
    def pending(self) -> bool:
        return self._request is not None or self._busy

    def request(self, request: OversizedOpen) -> None:
        if self._busy:
            self.app.push_info_message("Shrinking the image…")
            return
        self._request = request
        self._popup_requested = True

    def draw(self) -> None:
        request = self._request
        if request is None:
            return
        if self._popup_requested:
            imgui.open_popup(_POPUP_ID)
            self._popup_requested = False
        dialog = self.dialog
        opened, closed = dialog.begin(self.app, "Image too large", "common/status/warning", overlay=_OVERLAY)
        try:
            if not opened:
                # Replaced by another root popup: forget the request rather than reopen later.
                self._request = None
                return
            choice = ""
            if closed or imgui.is_key_pressed(imgui.Key.KEY_ESCAPE, False):
                choice = "cancel"
            else:
                new_width, new_height = downscaled_size(request.width, request.height)
                imgui.text_wrapped(_T(
                    "This image is {width} × {height} px. Image editing supports up to {limit} px per side."
                ).format(width=request.width, height=request.height, limit=MAX_EDIT_EDGE))
                dialog.gap(8.0)
                imgui.text_wrapped(_T(
                    "Edit a copy shrunk to {new_width} × {new_height} px? The original file is not changed; "
                    "the edited result keeps the smaller size."
                ).format(new_width=new_width, new_height=new_height))
                dialog.gap(12.0)
                choice = dialog.actions((
                    DialogAction("cancel", _T("Cancel"), "##ImageEditOversizedCancel"),
                    DialogAction("shrink", _T("Shrink and Edit"), "##ImageEditOversizedShrink", tone="primary"),
                ))
            if choice:
                imgui.close_current_popup()
                self._request = None
            if choice == "shrink":
                self._start(request)
        finally:
            dialog.end()

    def _start(self, request: OversizedOpen) -> None:
        self._busy = True
        self.app.push_info_message("Shrinking the image…")

        def run() -> None:
            try:
                shrunk = write_downscaled(Path(request.path))
            except (OSError, ValueError) as error:
                logger.warning("Cannot shrink oversized image %s: %s", request.path, error)
                Timer.put(self._fail)
                return
            Timer.put(lambda: self._finish(request, shrunk))

        threading.Thread(target=run, name="image-edit-shrink", daemon=True).start()

    def _fail(self) -> None:
        self._busy = False
        if not self.app.is_closed():
            self.app.push_error_message("The image could not be shrunk")

    def _finish(self, request: OversizedOpen, shrunk: Path) -> None:
        self._busy = False
        if self.app.is_closed():
            return
        try:
            request.reopen(shrunk.as_posix())
        except (OSError, ValueError, RuntimeError) as error:
            self.app.push_error_message(str(error))
