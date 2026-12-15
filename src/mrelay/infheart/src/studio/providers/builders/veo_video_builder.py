"""Veo 3.1 request builder.

Veo uses the shared ``/v2/service/video`` payload with two model-specific
constraints:

- the schema exposes only ``16:9`` and ``9:16``; a generic empty/auto/adaptive
  ratio becomes the model default ``16:9``;
- each input image must stay within 10,000,000 bytes.
"""

from __future__ import annotations

from typing import Any

from .sd2_builder import SD2Builder


class VeoVideoBuilder(SD2Builder):
    """Build the strict ``VeoVideoGenBo`` payload and bound its image uploads."""

    OSS_MAX_IMAGE_SIZE = 10_000_000

    def _normalize_aspect_ratio(self, value: Any) -> str:
        ratio = str(value or "").strip()
        return "16:9" if ratio.lower() in {"", "auto", "adaptive"} else ratio
