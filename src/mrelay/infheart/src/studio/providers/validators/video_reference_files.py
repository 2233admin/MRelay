from pathlib import Path

from ...core.exception import TranslatableParameterValidationException
from ...core.media_asset import IMAGE_SUFFIXES
from ...video_decoder.stream_info import read_video_stream_info


def validate_reference_file_size(path: Path, limit_bytes: int) -> None:
    if path.stat().st_size > limit_bytes:
        raise TranslatableParameterValidationException(
            "Reference file is too large: {name}. Maximum {size} MB.",
            name=path.name, size=limit_bytes // 1_000_000,
        )


def validate_reference_image(path: Path, limit_bytes: int) -> None:
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise TranslatableParameterValidationException(
            "Image references must be PNG, JPEG or WebP: {name}", name=path.name,
        )
    validate_reference_file_size(path, limit_bytes)


def validate_reference_video(path: Path, limit_bytes: int, *, min_fps: float, allow_mov_pcm: bool = False) -> None:
    suffix = path.suffix.lower()
    if suffix not in {".mp4", ".mov"}:
        raise TranslatableParameterValidationException("Video references must be MP4 or MOV: {name}", name=path.name)
    validate_reference_file_size(path, limit_bytes)
    try:
        streams = read_video_stream_info(path)
    except (OSError, ValueError) as error:
        raise TranslatableParameterValidationException(
            "Unable to read video info: {name} ({error})", name=path.name, error=error,
        ) from error
    if streams.video_codec not in {"h264", "hevc"}:
        raise TranslatableParameterValidationException("Video must use H.264 or H.265: {name}", name=path.name)
    pcm_allowed = allow_mov_pcm and suffix == ".mov"
    if not all(codec in {"aac", "mp3"} or (pcm_allowed and codec.startswith("pcm_"))
               for codec in streams.audio_codecs):
        message = (
            "Video audio must use AAC or MP3, or PCM in MOV: {name}" if allow_mov_pcm
            else "Video audio must use AAC or MP3: {name}"
        )
        raise TranslatableParameterValidationException(message, name=path.name)
    if not min_fps <= streams.average_fps <= 60:
        raise TranslatableParameterValidationException(
            "Video average frame rate must be {min_fps}–60 fps: {name}",
            min_fps=f"{min_fps:g}", name=path.name,
        )
