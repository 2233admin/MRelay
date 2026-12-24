"""Build the shared DCC payload for HappyWan and HappyWan Prime."""

from .base import ProviderRequest
from .sd2_builder import SD2Builder
from ..happywan_limits import MAX_AUDIO_BYTES, MAX_IMAGE_BYTES, MAX_VIDEO_BYTES
from ....i18n import _T


class HappyWanVideoBuilder(SD2Builder):
    OSS_MAX_IMAGE_SIZE = MAX_IMAGE_BYTES
    OSS_MAX_VIDEO_SIZE = MAX_VIDEO_BYTES
    OSS_MAX_AUDIO_SIZE = MAX_AUDIO_BYTES

    def _build_payload(self, request: ProviderRequest) -> dict:
        params = request.params
        paths = self._collect_upload_paths(params)
        prompt_def = request.model_config.get_parameter("prompt") or {}
        prompt = str(params.get("prompt") or params.get("user_prompt") or "")[:prompt_def["max_length"]]
        sef_mode = self._resolve_sef_mode(params.get("reference_strategy"))
        if sef_mode and not paths:
            raise ValueError(_T("Select at least one frame image."))
        if not prompt.strip() and not paths:
            raise ValueError(_T("Enter a prompt or add a reference asset."))

        frame_role = None
        if sef_mode and len(paths) == 1:
            role_def = request.model_config.get_parameter("single_frame_role") or {}
            frame_role = params.get("single_frame_role") or role_def["default"]
            if frame_role not in role_def["options"]:
                raise ValueError(_T("Select a valid single frame role."))
        audio = params.get("generate_audio")
        if audio is None:
            audio = request.model_config.get_parameter("generate_audio")["default"]
        if type(audio) is not bool:
            raise ValueError(_T("Generate Audio must be enabled or disabled."))

        payload = self._build_video_payload(request, paths)
        self._normalize_resource_set_id(payload)
        if prompt.strip():
            payload["prompt"] = prompt
        else:
            payload.pop("prompt")
        if frame_role is not None:
            payload["singleFrameRole"] = frame_role
        payload["generateAudio"] = audio
        return payload
