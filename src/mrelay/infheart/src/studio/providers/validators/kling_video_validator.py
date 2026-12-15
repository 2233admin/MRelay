from __future__ import annotations

from pathlib import Path

from .base import ReferenceRule
from .sd2_media_validator import SD2MediaValidator, rule_number
from ...core.exception import TranslatableParameterValidationException
from ....utils.image_processor import ImageProcessor


class KlingV4VideoValidator(SD2MediaValidator):
    """Validate Kling V4 reference assets before request building.

    Each media kind keeps its own clip window: a reference audio runs 5~30 s
    and all audio totals at most 90 s, while reference videos have no per-clip
    window and total at most 30 s. The backend publishes no image or video
    size window, so only the upload byte limits inherited from
    :class:`SD2MediaValidator` apply.
    """

    MAX_TOTAL_DURATION_SEC = 30.0
    MAX_AUDIO_DURATION_SEC = 90.0
    AUDIO_CLIP_DURATION_SEC: tuple[float, float] | None = (5.0, 30.0)
    VIDEO_CLIP_DURATION_SEC: tuple[float, float] | None = None

    def _clip_window(self, kind: str) -> tuple[float, float] | None:
        return self.AUDIO_CLIP_DURATION_SEC if kind == "Audio" else self.VIDEO_CLIP_DURATION_SEC

    def _validate_video_geometry(self, name: str, width: int, height: int) -> None:
        """Kling V4 publishes no reference-video size window."""

    def _video_geometry_rules(self) -> tuple[ReferenceRule, ...]:
        return ()


class KlingV4FlashVideoValidator(KlingV4VideoValidator):
    """Validate Kling V4 Flash reference assets before request building.

    The backend refuses these before pre-charge: the start frame and reference
    images need both sides of at least 300 px and a width/height ratio of
    2:5~5:2; each reference video runs 3~20 s, all videos total at most 20 s,
    and both sides stay within 700~4553 px. Flash takes no reference audio.
    """

    MAX_TOTAL_DURATION_SEC = 20.0
    VIDEO_CLIP_DURATION_SEC = (3.0, 20.0)
    MIN_IMAGE_SIDE_PIXELS = 300
    MIN_IMAGE_ASPECT_RATIO = 0.4
    MAX_IMAGE_ASPECT_RATIO = 2.5
    MIN_VIDEO_SIDE_PIXELS = 700
    MAX_VIDEO_SIDE_PIXELS = 4553

    def _validate_images(self, paths: list[Path]) -> None:
        super()._validate_images(paths)
        for path in paths:
            size = ImageProcessor.get_image_size(str(path))
            if size is None:
                # 读不出尺寸的图片交给上传前的图片处理链路兜底, 这里不误拦。
                continue
            width, height = size
            self._validate_image_geometry(path.name, width, height)

    def _validate_image_geometry(self, name: str, width: int, height: int) -> None:
        if min(width, height) < self.MIN_IMAGE_SIDE_PIXELS:
            raise TranslatableParameterValidationException(
                "Image dimensions are not supported: {name} ({width}x{height}), each side must be at least {min_px} px.",
                name=name,
                width=width,
                height=height,
                min_px=self.MIN_IMAGE_SIDE_PIXELS,
            )
        ratio = width / height
        if not self.MIN_IMAGE_ASPECT_RATIO <= ratio <= self.MAX_IMAGE_ASPECT_RATIO:
            raise TranslatableParameterValidationException(
                "Media aspect ratio is not supported: {name} ({width}x{height}), width/height must be {min_ratio}-{max_ratio}.",
                name=name,
                width=width,
                height=height,
                min_ratio=self.MIN_IMAGE_ASPECT_RATIO,
                max_ratio=self.MAX_IMAGE_ASPECT_RATIO,
            )

    def _image_geometry_rules(self) -> tuple[ReferenceRule, ...]:
        return self._image_side_rule(), self._image_ratio_rule()

    def _image_side_rule(self) -> ReferenceRule:
        return ReferenceRule.of("Each side at least {min_px} px", min_px=self.MIN_IMAGE_SIDE_PIXELS)

    def _image_ratio_rule(self) -> ReferenceRule:
        return ReferenceRule.of("Width/height ratio {min_ratio}-{max_ratio}",
                                min_ratio=rule_number(self.MIN_IMAGE_ASPECT_RATIO),
                                max_ratio=rule_number(self.MAX_IMAGE_ASPECT_RATIO))

    def _image_geometry_issues(self, width: int, height: int) -> tuple[ReferenceRule, ...]:
        issues: list[ReferenceRule] = []
        if min(width, height) < self.MIN_IMAGE_SIDE_PIXELS:
            issues.append(self._image_side_rule())
        if height > 0 and not self.MIN_IMAGE_ASPECT_RATIO <= width / height <= self.MAX_IMAGE_ASPECT_RATIO:
            issues.append(self._image_ratio_rule())
        return tuple(issues)

    def _video_geometry_rules(self) -> tuple[ReferenceRule, ...]:
        return (self._video_side_rule(),)

    def _video_side_rule(self) -> ReferenceRule:
        return ReferenceRule.of("Each side {min_px}-{max_px} px",
                                min_px=self.MIN_VIDEO_SIDE_PIXELS, max_px=self.MAX_VIDEO_SIDE_PIXELS)

    def _video_geometry_issues(self, width: int, height: int) -> tuple[ReferenceRule, ...]:
        inside = (self.MIN_VIDEO_SIDE_PIXELS <= width <= self.MAX_VIDEO_SIDE_PIXELS
                  and self.MIN_VIDEO_SIDE_PIXELS <= height <= self.MAX_VIDEO_SIDE_PIXELS)
        return () if inside else (self._video_side_rule(),)

    def _validate_video_geometry(self, name: str, width: int, height: int) -> None:
        """Both sides of a reference video must stay within 700~4553 px."""
        if not (
            self.MIN_VIDEO_SIDE_PIXELS <= width <= self.MAX_VIDEO_SIDE_PIXELS
            and self.MIN_VIDEO_SIDE_PIXELS <= height <= self.MAX_VIDEO_SIDE_PIXELS
        ):
            raise TranslatableParameterValidationException(
                "Media dimensions are not supported: {name} ({width}x{height}), each side must be {min_px}-{max_px} px.",
                name=name,
                width=width,
                height=height,
                min_px=self.MIN_VIDEO_SIDE_PIXELS,
                max_px=self.MAX_VIDEO_SIDE_PIXELS,
            )
