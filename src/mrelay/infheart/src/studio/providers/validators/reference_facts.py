"""Read the facts the reference checks need from the panel's media assets, cached for the draw loop.

The panel draws every frame, so the check is keyed on the model and the
reference list's revision: it reruns only when a reference is added, removed,
replaced, reordered or edited (frame range), and each file is read at most once.
"""

from __future__ import annotations

import math
import os
import weakref
from typing import TYPE_CHECKING

from .reference_requirements import (
    EMPTY_REFERENCE_CHECK,
    ReferenceCheck,
    check_references,
    multi_source_requirements,
    reference_validators,
)
from ...core.asset_list import MediaType
from ...core.media_asset import MediaAsset, MediaAssetList, MediaSource
from ...core.media_formats import MEDIA_FORMATS
from ....utils.audio_info import get_audio_duration
from ....utils.image_processor import ImageProcessor
from ....utils.mp4_info import get_mp4_info

if TYPE_CHECKING:
    from ...config.model_config import ModelConfig


class AssetReferenceFacts:
    """Facts of one panel reference; a file is opened only when a rule asks, and only once."""

    def __init__(self, path: str, media_type: MediaType, source_type: MediaSource, duration_seconds: float) -> None:
        self._path = path
        self._media_type = media_type
        self._is_file = not source_type.is_render_source and bool(path)
        frame_range = source_type == MediaSource.VIDEO_FRAME_RANGE
        self._frame_range_seconds = (
            duration_seconds if frame_range and math.isfinite(duration_seconds) and duration_seconds > 0.0 else None
        )
        self._size_read = False
        self._size: int | None = None
        self._image_read = False
        self._image: tuple[int, int] | None = None
        self._video_read = False
        self._video: tuple[float, int, int] | None = None
        self._audio_read = False
        self._audio: float | None = None

    @property
    def media_type(self) -> MediaType:
        return self._media_type

    def size_bytes(self) -> int | None:
        if not self._size_read:
            self._size_read = True
            if self._is_file:
                try:
                    self._size = os.path.getsize(self._path)
                except OSError:
                    self._size = None
        return self._size

    def image_size(self) -> tuple[int, int] | None:
        if not self._image_read:
            self._image_read = True
            if self._is_file and self._media_type == MediaType.IMAGE:
                self._image = ImageProcessor.get_image_size(self._path)
        return self._image

    def video_size(self) -> tuple[int, int] | None:
        info = self._video_info()
        return None if info is None else (info[1], info[2])

    def duration(self) -> float | None:
        if self._media_type == MediaType.VIDEO:
            if self._frame_range_seconds is not None:
                return self._frame_range_seconds
            info = self._video_info()
            return None if info is None else info[0]
        if self._media_type == MediaType.AUDIO:
            return self._audio_duration()
        return None

    def format_supported(self) -> bool:
        if not self._is_file or self._media_type != MediaType.AUDIO:
            return True
        return MEDIA_FORMATS.is_supported(self._path, "generation_reference")

    def _video_info(self) -> tuple[float, int, int] | None:
        if not self._video_read:
            self._video_read = True
            if self._is_file and self._media_type == MediaType.VIDEO:
                try:
                    info = get_mp4_info(self._path)
                    self._video = (float(info.duration), int(info.width), int(info.height))
                except Exception:
                    # Unreadable files are the submit check's to report; the badge only shows provable faults.
                    self._video = None
        return self._video

    def _audio_duration(self) -> float | None:
        if not self._audio_read:
            self._audio_read = True
            if self._is_file:
                try:
                    duration = float(get_audio_duration(self._path))
                    self._audio = duration if duration > 0.0 else None
                except Exception:
                    self._audio = None
        return self._audio


_AssetKey = tuple[str, MediaType, MediaSource, float]
_FACTS_CACHE: dict[_AssetKey, AssetReferenceFacts] = {}
_FACTS_CACHE_LIMIT = 256
# One cached check per reference list (each panel/window has its own), keyed by model and list revision.
_CHECKS: weakref.WeakKeyDictionary[MediaAssetList, tuple[ModelConfig, int, ReferenceCheck]] = (
    weakref.WeakKeyDictionary()
)


def _asset_key(asset: MediaAsset) -> _AssetKey:
    return asset.path, asset.media_type, asset.source_type, float(asset.duration_seconds)


def _facts_for(key: _AssetKey) -> AssetReferenceFacts:
    facts = _FACTS_CACHE.get(key)
    if facts is None:
        if len(_FACTS_CACHE) >= _FACTS_CACHE_LIMIT:
            _FACTS_CACHE.clear()
        facts = _FACTS_CACHE[key] = AssetReferenceFacts(*key)
    return facts


def multi_source_check(model_config: ModelConfig | None, assets: MediaAssetList | None) -> ReferenceCheck:
    """The multi-source check of ``assets`` under ``model_config``.

    Per frame this is an identity and revision compare; the check itself reruns
    only after the model changes or the list's revision moves.
    """
    if model_config is None or not assets:
        return EMPTY_REFERENCE_CHECK
    cached = _CHECKS.get(assets)
    if cached is not None and cached[0] is model_config and cached[1] == assets.revision:
        return cached[2]
    requirements = multi_source_requirements(model_config)
    result = EMPTY_REFERENCE_CHECK if requirements is None else check_references(
        requirements, reference_validators(model_config), [_facts_for(_asset_key(asset)) for asset in assets])
    _CHECKS[assets] = (model_config, assets.revision, result)
    return result

