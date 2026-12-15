from pathlib import Path

from .base import ProviderValidationContext, ReferenceFacts, ReferenceRule
from .sd2_media_validator import SD2MediaValidator
from .video_reference_files import validate_reference_file_size, validate_reference_image, validate_reference_video
from ..happywan_limits import MAX_AUDIO_BYTES, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES
from ...core.asset_list import MediaType
from ...core.exception import TranslatableParameterValidationException
from ...core.video_reference_validation import check_video_reference_requirement
from ....utils.image_processor import ImageProcessor


class HappyWanVideoValidator(SD2MediaValidator):
    """Check DCC upload limits and the HappyWan input geometry and encoding."""

    MAX_IMAGE_BYTES = MAX_IMAGE_BYTES
    MAX_VIDEO_BYTES = MAX_VIDEO_BYTES
    MAX_CLIP_DURATION_SEC = 45.0
    MAX_TOTAL_DURATION_SEC = 45.0
    MAX_AUDIO_DURATION_SEC = 45.0

    def validate(self, context: ProviderValidationContext) -> None:
        refusal = check_video_reference_requirement(context.model_config, context.params.get)
        if refusal is not None:
            raise refusal
        super().validate(context)

    def _validate_prompt(self, params: dict) -> None:
        if not self._collect_asset_paths(params) and not params.get("user_prompt"):
            super()._validate_prompt(params)

    def _validate_images(self, paths: list[Path]) -> None:
        for path in paths:
            validate_reference_image(path, MAX_IMAGE_BYTES)
            dimensions = ImageProcessor.get_image_size(str(path))
            if not dimensions:
                raise TranslatableParameterValidationException("Unable to read image size: {name}", name=path.name)
            self._validate_geometry(path.name, *dimensions, max_side=8000)

    def _validate_audio(self, paths: list[Path]) -> None:
        for path in paths:
            validate_reference_file_size(path, MAX_AUDIO_BYTES)
        super()._validate_audio(paths)

    def _validate_video_file(self, path: Path) -> None:
        validate_reference_video(path, MAX_VIDEO_BYTES, min_fps=24, allow_mov_pcm=True)

    def _validate_video_geometry(self, name: str, width: int, height: int) -> None:
        self._validate_geometry(name, width, height, max_side=4096)

    def reference_rules(self, media_type: MediaType) -> tuple[ReferenceRule, ...]:
        rules = super().reference_rules(media_type)
        if media_type == MediaType.AUDIO:
            return (self._size_rule(MAX_AUDIO_BYTES), *rules)
        if media_type == MediaType.VIDEO:
            return (*rules, ReferenceRule.of("H.264 or H.265, 24–60 fps"))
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

    def _image_geometry_rules(self) -> tuple[ReferenceRule, ...]:
        return self._geometry_rules(8000)

    def _video_geometry_rules(self) -> tuple[ReferenceRule, ...]:
        return self._geometry_rules(4096)

    def _image_geometry_issues(self, width: int, height: int) -> tuple[ReferenceRule, ...]:
        return self._geometry_issues(width, height, 8000)

    def _video_geometry_issues(self, width: int, height: int) -> tuple[ReferenceRule, ...]:
        return self._geometry_issues(width, height, 4096)

    @staticmethod
    def _geometry_rules(max_side: int) -> tuple[ReferenceRule, ...]:
        return (ReferenceRule.of("Each side {min_px}-{max_px} px", min_px=240, max_px=max_side),
                ReferenceRule.of("Long side at most {ratio} times the short side", ratio=8))

    def _geometry_issues(self, width: int, height: int, max_side: int) -> tuple[ReferenceRule, ...]:
        side_rule, ratio_rule = self._geometry_rules(max_side)
        short, long = sorted((width, height))
        issues = []
        if short < 240 or long > max_side:
            issues.append(side_rule)
        if long > 8 * short:
            issues.append(ratio_rule)
        return tuple(issues)

    def _validate_geometry(self, name: str, width: int, height: int, *, max_side: int) -> None:
        if self._geometry_issues(width, height, max_side):
            raise TranslatableParameterValidationException(
                "Unsupported reference dimensions: {name} ({width} × {height}). Each side must be 240–{max_px} px and the ratio at most 8:1.",
                name=name, width=width, height=height, max_px=max_side,
            )
