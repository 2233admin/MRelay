"""Images the model service refused: leave them out and send the round again.

A provider that cannot read one image ("Could not process image", HTTP 400) refuses the whole request, and the
image stays in the history: every later turn of the conversation, 继续 included, fails the same way. The guard
wraps the round's attachment transport, notes which images each request sent and which a request already got
through with, and on a refusal leaves out the images that were new in the refused request (all the images it sent
when none was new). The model reads "[image unavailable: name]" in their place. The refused paths are kept on the
session, so the conversation's later turns leave them out too.
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from .llm.openai_client import AttachmentUnavailableError

# How a provider says it could not read an image (lower case).
REFUSAL_MARKERS = ("could not process image", "unable to process image", "cannot process image",
                   "failed to process image", "invalid image", "image could not be", "unsupported image",
                   "image format is not supported", "image_parse_error", "invalid_image")
# Refusals one round recovers from before the error reaches the chat.
MAX_IMAGE_DROPS = 2


def is_image_refusal(text: str) -> bool:
    lowered = (text or "").casefold()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


def session_sets(session) -> tuple[set[str], set[str]]:
    """The session's (refused, accepted) image paths; they live as long as the session object."""
    state = session.__dict__
    return state.setdefault("_refused_images", set()), state.setdefault("_accepted_images", set())


class ImageGuard:
    """An attachment transport that leaves out refused images and remembers which images went through."""

    def __init__(self, inner, refused: set[str], accepted: set[str]) -> None:
        self._inner = inner
        self.refused = refused
        self.accepted = accepted
        self.sent: set[str] = set()

    def prepare(self, paths: Sequence[str]) -> None:
        self._inner.prepare([path for path in paths if path not in self.refused])

    def image_ref(self, path: str) -> str:
        if path in self.refused:
            raise AttachmentUnavailableError(f"The model service could not read this image: {Path(path).name}")
        reference = self._inner.image_ref(path)
        self.sent.add(path)
        return reference

    def file_ref(self, path: str) -> tuple[str, str]:
        return self._inner.file_ref(path)

    def round_ok(self) -> None:
        """The request went through: its images are readable."""
        self.accepted |= self.sent
        self.sent.clear()

    def refuse(self) -> list[str]:
        """The request was refused for an image: leave out its new images (all of its images when none was new).
        Returns the paths left out; [] when it sent none (the refusal is not about these images)."""
        new = self.sent - self.accepted or set(self.sent)
        self.refused |= new
        self.sent.clear()
        return sorted(new)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


__all__ = ["ImageGuard", "MAX_IMAGE_DROPS", "REFUSAL_MARKERS", "is_image_refusal", "session_sets"]
