"""Cheap channel capability checks shared by drafts and final submissions."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from ..config.model_config import resolve_dynamic_default, resolve_dynamic_options
from .asset_list import MediaType, SequentialAssetList
from .exception import TranslatableParameterValidationException

if TYPE_CHECKING:
    from ..config.model_config import ModelConfig


ReferenceValue = str | int | float | bool | dict | list | tuple | SequentialAssetList | None


def check_video_reference_requirement(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
) -> TranslatableParameterValidationException | None:
    """Use the selected channel's explicit text_only capability.

    Official H3 supports text-to-video. A channel can disable it by declaring
    text_only=False on multi_source_media in paramsConfigJson. Missing metadata
    must not invent a restriction. A model that declares
    ``both_frames_max_duration`` on start_end_frames bounds requests using both
    frames, and ``dynamic_options`` on aspect_ratio narrow the ratio per
    reference mode. A model without the matching parameter cannot accept that
    mode's inputs at all. No network, decoding, or rendering occurs here.
    """
    if model_config.category != "VIDEO_GENERATION":
        return None
    strategy = _value_or_default(model_config, get_value, "reference_strategy")
    if strategy == "StartEndFrame" and model_config.get_parameter("start_end_frames") is None:
        return TranslatableParameterValidationException(
            "Start/end frame mode is not supported by model '{model_name}'.",
            model_name=model_config.model_name,
        )
    if strategy != "StartEndFrame" and model_config.get_parameter("multi_source_media") is None:
        references = (
            get_value("multi_source_media")
            or get_value("reference_images")
            or get_value("main_image")
            or get_value("image_path")
        )
        if _has_reference(references):
            return TranslatableParameterValidationException(
                "Reference assets are not supported by model '{model_name}'.",
                model_name=model_config.model_name,
            )
    frames = model_config.get_parameter("start_end_frames") or {}
    refusal = _check_both_frames_duration(model_config, get_value, frames)
    if refusal is not None:
        return refusal
    refusal = _check_aspect_ratio_options(model_config, get_value)
    if refusal is not None:
        return refusal
    if frames.get("required") is True:
        return _check_required_frames(model_config, get_value, frames)
    parameter = "start_end_frames" if strategy == "StartEndFrame" else "multi_source_media"
    references = get_value(parameter) or get_value("reference_images")
    prompt_definition = model_config.get_parameter("prompt") or {}
    optional_prompt = prompt_definition.get("required") is False
    requires_frame = frames.get("required_when") == {"reference_strategy": strategy}
    prompt_limit = prompt_definition.get("max_length")
    if requires_frame or optional_prompt:
        by_param = get_value("__render_source_info_by_param")
        info = by_param.get(parameter) if isinstance(by_param, dict) else get_value("__render_source_info")
        has_media = _has_reference(references) or (isinstance(info, dict) and bool(info.get("render_sources")))
        if requires_frame and not has_media:
            return TranslatableParameterValidationException("Select at least one frame image.")
        if optional_prompt and not has_media:
            prompt = get_value("prompt") or get_value("user_prompt")
            if not isinstance(prompt, str) or not prompt[:prompt_limit].strip():
                return TranslatableParameterValidationException("Enter a prompt or add a reference asset.")
    if not optional_prompt and type(prompt_limit) is int:
        prompt = get_value("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            return TranslatableParameterValidationException("Prompt cannot be empty.")
        if len(prompt) > prompt_limit:
            return TranslatableParameterValidationException("Prompt must be at most {limit} characters.", limit=prompt_limit)
    definition = model_config.get_parameter("multi_source_media") or {}
    text_only = definition.get("text_only")
    if text_only is not False:
        return None
    if _has_reference(references):
        return None
    return TranslatableParameterValidationException(
        "{model_name} on channel {channel} requires at least one reference asset; text-only video generation is unavailable on this channel.",
        model_name=model_config.model_name,
        channel=model_config.channel,
    )


def _check_required_frames(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
    definition: dict,
) -> TranslatableParameterValidationException | None:
    """Validate image-only video inputs at UI, service and builder boundaries."""
    prompt = get_value("prompt") or get_value("user_prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        return TranslatableParameterValidationException("Prompt cannot be empty.")
    for name in ("reference_strategy", "resolution", "aspect_ratio", "motion", "duration"):
        parameter = model_config.get_parameter(name) or {}
        value = get_value(name)
        if value is None:
            value = parameter.get("default")
        options = parameter.get("options")
        invalid = bool(options) and value not in options
        if name == "duration":
            invalid = type(value) is not int or not parameter["min"] <= value <= parameter["max"]
        if invalid:
            return TranslatableParameterValidationException(
                "{parameter} '{value}' is not supported by model '{model_name}'",
                parameter=name, value=value, model_name=model_config.model_name,
            )
    if any(get_value(name) for name in ("multi_source_media", "main_image", "image_path")):
        return TranslatableParameterValidationException("Start/end frame mode only supports image references.")
    parameter_name = "start_end_frames"
    references = get_value(parameter_name)
    if references is None:
        parameter_name = "reference_images"
        references = get_value(parameter_name)
    if not isinstance(references, (list, tuple, SequentialAssetList)) or not references:
        return TranslatableParameterValidationException("A start frame is required for this video model.")
    limit = definition["limit"]
    if len(references) > limit:
        return TranslatableParameterValidationException(
            "{parameter} supports at most {limit} images", parameter="start_end_frames", limit=limit,
        )
    if isinstance(references, SequentialAssetList):
        valid = all(asset.to_dict().get("media_type", "image") == MediaType.IMAGE and
                    (asset.source_type.is_render_source or bool(asset.path.strip())) for asset in references)
    else:
        pending_slots = _pending_image_slots(get_value, parameter_name)
        valid = all(isinstance(path, str) and (bool(path.strip()) or index in pending_slots)
                    for index, path in enumerate(references))
    if not valid:
        return TranslatableParameterValidationException("Start/end frame mode only supports image references.")
    return None


def _check_both_frames_duration(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
    definition: dict,
) -> TranslatableParameterValidationException | None:
    """Refuse a start-and-end-frame request longer than the model allows for two frames.

    Only a request that fills both frame slots is bounded; a single start frame keeps
    the ordinary duration range. A slot still waiting for its camera render counts,
    because the render fills it before upload.
    """
    limit = definition.get("both_frames_max_duration")
    if type(limit) is not int or _value_or_default(model_config, get_value, "reference_strategy") != "StartEndFrame":
        return None
    frames = get_value("start_end_frames")
    if not isinstance(frames, (list, tuple, SequentialAssetList)) or len(frames) < 2:
        return None
    duration = _value_or_default(model_config, get_value, "duration")
    if type(duration) is not int or duration <= limit:
        return None
    return TranslatableParameterValidationException(
        "With both start and end frames, {model_name} supports at most {limit}s. Shorten the duration or remove the end frame.",
        model_name=model_config.model_name,
        limit=limit,
    )


def _check_aspect_ratio_options(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
) -> TranslatableParameterValidationException | None:
    """Refuse an aspect ratio the selected reference mode excludes.

    Kling V4 Flash follows the start frame in start-frame mode, so its rules
    leave only adaptive there. The panel dropdown already narrows its options;
    this keeps service and Agent requests on the same rule.
    """
    definition = model_config.get_parameter("aspect_ratio") or {}
    if not definition.get("dynamic_options"):
        return None
    def mode_value(name: str) -> ReferenceValue:
        return _value_or_default(model_config, get_value, name)

    value = get_value("aspect_ratio")
    if value is None:
        value = resolve_dynamic_default(definition, mode_value)
    allowed = resolve_dynamic_options(definition, mode_value)
    if value is None or value in allowed:
        return None
    return TranslatableParameterValidationException(
        "{model_name} does not support aspect ratio {aspect_ratio} with the selected reference mode. Use one of: {options}.",
        model_name=model_config.model_name,
        aspect_ratio=value,
        options=", ".join(allowed),
    )


def _value_or_default(
    model_config: ModelConfig,
    get_value: Callable[[str], ReferenceValue],
    name: str,
) -> ReferenceValue:
    value = get_value(name)
    return value if value is not None else (model_config.get_parameter(name) or {}).get("default")


def _pending_image_slots(get_value: Callable[[str], ReferenceValue], parameter_name: str) -> set[int]:
    """Submission freezes render sources as empty paths until RenderProcessor runs."""
    by_param = get_value("__render_source_info_by_param")
    info = by_param.get(parameter_name) if isinstance(by_param, dict) else get_value("__render_source_info")
    sources = info.get("render_sources") if isinstance(info, dict) else None
    if not isinstance(sources, list):
        return set()
    return {
        source["seq"] - 1
        for source in sources
        if isinstance(source, dict)
        and type(source.get("seq")) is int and source["seq"] > 0
        and source.get("source_type") in ("camera", "frame")
        and source.get("media_type", "image") == MediaType.IMAGE
    }


def _has_reference(value: ReferenceValue) -> bool:
    if isinstance(value, SequentialAssetList):
        return any(asset.source_type.is_render_source or bool(asset.path.strip()) for asset in value)
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple)):
        return any(isinstance(path, str) and bool(path.strip()) for path in value)
    return False
