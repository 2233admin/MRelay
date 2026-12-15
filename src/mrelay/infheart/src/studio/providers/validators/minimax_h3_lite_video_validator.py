from pathlib import Path

from .base import ReferenceFacts, ReferenceRule
from .minimax_video_validator import MiniMaxVideoValidator
from .video_reference_files import validate_reference_file_size, validate_reference_image, validate_reference_video
from ..minimax_h3_lite_limits import MAX_AUDIO_BYTES, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES
from ...core.asset_list import MediaType


class MiniMaxH3LiteVideoValidator(MiniMaxVideoValidator):
    """Reuse MiniMax's geometry and clip windows with the Lite file limits."""

    MAX_IMAGE_BYTES = MAX_IMAGE_BYTES
    MAX_VIDEO_BYTES = MAX_VIDEO_BYTES

    def _validate_image_size(self, path: Path) -> None:
        validate_reference_image(path, MAX_IMAGE_BYTES)

    def _validate_audio(self, paths: list[Path]) -> None:
        for path in paths:
            validate_reference_file_size(path, MAX_AUDIO_BYTES)
        super()._validate_audio(paths)

    def _validate_video_file(self, path: Path) -> None:
        validate_reference_video(path, MAX_VIDEO_BYTES, min_fps=23.976)

    def reference_rules(self, media_type: MediaType) -> tuple[ReferenceRule, ...]:
        rules = super().reference_rules(media_type)
        if media_type == MediaType.AUDIO:
            return (self._size_rule(MAX_AUDIO_BYTES), *rules)
        if media_type == MediaType.VIDEO:
            return (*rules, ReferenceRule.of("H.264 or H.265, 23.976–60 fps"))
        return rules

    def reference_issues(self, facts: ReferenceFacts) -> tuple[ReferenceRule, ...]:
        issues = super().reference_issues(facts)
        if facts.media_type == MediaType.AUDIO:
            return (*issues, *self._size_issues(facts.size_bytes(), MAX_AUDIO_BYTES))
        return issues

    def _size_issues(self, size: int | None, limit_bytes: int) -> tuple[ReferenceRule, ...]:
        return (self._size_rule(limit_bytes),) if size is not None and size > limit_bytes else ()

    @staticmethod
    def _size_rule(limit_bytes: int) -> ReferenceRule:
        return ReferenceRule.of("Each file at most {size} MB", size=limit_bytes // 1_000_000)
