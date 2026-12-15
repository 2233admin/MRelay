from __future__ import annotations

from .base import ReferenceRule
from .seedance25_media_validator import Seedance25MediaValidator


class MagiVideoValidator(Seedance25MediaValidator):
    """Validate MAGI 2 reference assets before request building.

    MAGI 2 shares Seedance 2.5's clip windows: each reference video or audio
    runs 2-30 s and each media kind totals at most 30 s. The catalog publishes
    no reference-video geometry window, so the inherited 480-720p check is
    intentionally disabled.
    """

    def _validate_video_geometry(self, name: str, width: int, height: int) -> None:
        """MAGI 2 publishes no reference-video size window."""

    def _video_geometry_rules(self) -> tuple[ReferenceRule, ...]:
        return ()
