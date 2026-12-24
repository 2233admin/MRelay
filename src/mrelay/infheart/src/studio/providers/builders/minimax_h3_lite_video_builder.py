from .base import ProviderRequest
from .sd2_builder import SD2Builder
from ..minimax_h3_lite_limits import MAX_AUDIO_BYTES, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES
from ...config.model_config import resolve_dynamic_default
from ...core.video_reference_validation import check_video_reference_requirement


class MiniMaxH3LiteVideoBuilder(SD2Builder):
    """Build the dedicated DCC payload using the shared video upload path."""

    OSS_MAX_IMAGE_SIZE = MAX_IMAGE_BYTES
    OSS_MAX_VIDEO_SIZE = MAX_VIDEO_BYTES
    OSS_MAX_AUDIO_SIZE = MAX_AUDIO_BYTES

    def _build_payload(self, request: ProviderRequest) -> dict:
        params = request.params
        refusal = check_video_reference_requirement(request.model_config, params.get)
        if refusal is not None:
            raise refusal
        payload = super()._build_payload(request)
        if params.get("aspect_ratio") is None:
            definition = request.model_config.get_parameter("aspect_ratio") or {}
            payload["aspectRatio"] = resolve_dynamic_default(definition, params.get, "16:9")
        self._normalize_resource_set_id(payload)
        return payload
