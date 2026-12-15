"""MAGI 2 request builder.

MAGI 2 reuses the shared ``/v2/service/video`` payload, with two model-specific
differences:

- ``aspectRatio`` accepts ``auto`` instead of ``adaptive``. A reference-mode
  request defaults to 16:9; a start/end-frame request defaults to ``auto`` so
  the result follows the first frame.
- ``generateAudio`` is part of the MAGI schema and must be sent only for
  models that declare the local ``generate_audio`` parameter.
"""

from __future__ import annotations

from typing import Any

from .base import ProviderRequest
from .sd2_builder import SD2Builder


class MagiVideoBuilder(SD2Builder):
    """Build the strict ``MagiVideoGenBo`` payload from shared video parameters."""

    def _build_payload(self, request: ProviderRequest) -> dict[str, Any]:
        payload = super()._build_payload(request)
        params = request.params
        payload["aspectRatio"] = self._magi_aspect_ratio(params)
        generate_audio = self._generate_audio(request)
        if generate_audio is not None:
            payload["generateAudio"] = generate_audio
        return payload

    def _magi_aspect_ratio(self, params: dict[str, Any]) -> str:
        """Map the generic ratio sentinel onto MAGI's mode-specific defaults."""
        value = str(params.get("aspect_ratio") or "").strip()
        if value.lower() not in {"", "auto", "adaptive"}:
            return value
        return "auto" if self._resolve_sef_mode(params.get("reference_strategy")) else "16:9"

    @staticmethod
    def _generate_audio(request: ProviderRequest) -> bool | None:
        """The local toggle when the model declares one; otherwise leave it to the backend."""
        definition = request.model_config.get_parameter("generate_audio")
        if definition is None:
            return None
        value = request.params.get("generate_audio")
        if isinstance(value, bool):
            return value
        return definition.get("default") is not False
