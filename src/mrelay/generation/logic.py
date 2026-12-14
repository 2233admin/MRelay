"""Pure helpers for generation: workflow allowlist, fixed templates, multipart bodies, file checks."""

from __future__ import annotations

import hashlib
import json
import math
import re
import secrets
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

ALLOWED_NODES = frozenset(
    {
        "CheckpointLoaderSimple",
        "ImageOnlyCheckpointLoader",
        "CLIPTextEncode",
        "EmptyLatentImage",
        "KSampler",
        "VAEDecode",
        "VAEEncode",
        "VAEEncodeForInpaint",
        "LoadImage",
        "LoadImageMask",
        "ImageCompositeMasked",
        "SaveImage",
        "SVD_img2vid_Conditioning",
        "VideoLinearCFGGuidance",
        "CreateVideo",
        "SaveVideo",
        "ModelSamplingAuraFlow",
        "EmptyLatentHunyuan3Dv2",
        "CLIPVisionEncode",
        "Hunyuan3Dv2Conditioning",
        "VAEDecodeHunyuan3D",
        "VoxelToMesh",
        "SaveGLB",
        "UNETLoader",
        "CLIPLoader",
        "VAELoader",
        "CLIPVisionLoader",
        "WanFirstLastFrameToVideo",
        "ModelSamplingSD3",
    }
)
MAX_NODES = 300
MAX_TEXT = 8000
NODE_ID = re.compile(r"[0-9]{1,4}")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
TASK_ID = re.compile(r"[A-Za-z0-9_-]{1,150}")
IMAGE_INPUTS = frozenset({"LoadImage", "LoadImageMask"})
TRIPO_MODEL = "v3.1-20260211"


class GenerationError(ValueError):
    pass


def _is_link(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 2
        and isinstance(value[0], str)
        and isinstance(value[1], int)
        and not isinstance(value[1], bool)
    )


def _allowed(node: Any) -> bool:
    kind = node.get("class_type") if isinstance(node, Mapping) else None
    return isinstance(kind, str) and kind in ALLOWED_NODES


def validate_workflow(graph: Any) -> dict[str, dict]:
    if not isinstance(graph, Mapping) or not 0 < len(graph) <= MAX_NODES:
        raise GenerationError("工作流节点数量无效")
    rejected = [
        f"{node_id}({node.get('class_type') if isinstance(node, Mapping) else '?'})"
        for node_id, node in graph.items()
        if not _allowed(node)
    ]
    if rejected:
        raise GenerationError("工作流含不在白名单中的节点: " + ", ".join(rejected))
    for node_id, node in graph.items():
        if not isinstance(node_id, str) or not NODE_ID.fullmatch(node_id):
            raise GenerationError(f"节点编号无效: {node_id!r}")
        if not isinstance(node, Mapping) or set(node) - {"class_type", "inputs", "_meta"}:
            raise GenerationError(f"节点 {node_id} 结构无效")
        kind = node.get("class_type")
        if kind not in ALLOWED_NODES:
            raise GenerationError(f"节点 {node_id} 的类型不在白名单: {kind!r}")
        inputs = node.get("inputs")
        if not isinstance(inputs, Mapping):
            raise GenerationError(f"节点 {node_id} 缺少 inputs")
        for name, value in inputs.items():
            if not isinstance(name, str):
                raise GenerationError(f"节点 {node_id} 的参数名无效")
            if _is_link(value):
                if value[0] not in graph or not 0 <= value[1] <= 16:
                    raise GenerationError(f"节点 {node_id} 的连接 {name} 无效")
            elif isinstance(value, str):
                if len(value) > MAX_TEXT:
                    raise GenerationError(f"节点 {node_id} 的文本超过 {MAX_TEXT} 字符")
            elif (
                value is None
                or isinstance(value, bool | int)
                or (isinstance(value, float) and math.isfinite(value))
            ):
                continue
            else:
                raise GenerationError(f"节点 {node_id} 的参数 {name} 类型无效")
        if kind in IMAGE_INPUTS and not (
            isinstance(inputs.get("image"), str) and NAME.fullmatch(inputs["image"])
        ):
            raise GenerationError(f"节点 {node_id} 的图片名无效")
    return {str(k): {"class_type": v["class_type"], "inputs": dict(v["inputs"])} for k, v in graph.items()}


MODES: dict[str, tuple[dict[str, int], dict[str, int]]] = {
    "image": ({}, {"SaveImage": 1}),
    "inpaint": ({"LoadImage": 1, "LoadImageMask": 1}, {"SaveImage": 1}),
    "video": ({"LoadImage": 1}, {"SaveVideo": 1}),
    "glb": ({"LoadImage": 1}, {"SaveGLB": 1}),
    "first_last": ({"LoadImage": 2}, {"SaveVideo": 1}),
    "panorama": ({}, {"SaveImage": 1}),
}
IO_NODES = frozenset({"LoadImage", "LoadImageMask", "SaveImage", "SaveVideo", "SaveGLB"})
MAX_WORKFLOW = 1024 * 1024


def check_mode(graph: Mapping[str, Mapping], mode: str) -> dict[str, str]:
    """Require exactly the input and output nodes the mode needs; return the id of each one."""
    if mode not in MODES:
        raise GenerationError(f"不支持的模式: {mode}")
    inputs, outputs = MODES[mode]
    expected = {**inputs, **outputs}
    found: dict[str, list[str]] = {}
    for node_id, node in graph.items():
        if node["class_type"] in IO_NODES:
            found.setdefault(node["class_type"], []).append(node_id)
    extra = []
    for kind, ids in found.items():
        if kind not in expected:
            extra += [f"{i}({kind})" for i in ids]
        elif len(ids) > expected[kind]:
            extra += [f"{i}({kind})" for i in ids[expected[kind] :]]
    if extra:
        raise GenerationError("节点与模式不符，只允许该模式的输入输出节点: " + ", ".join(extra))
    missing = [kind for kind, count in expected.items() if len(found.get(kind, [])) != count]
    if missing:
        raise GenerationError(f"缺少模式所需的节点: {', '.join(missing)}")
    if mode == "panorama":
        sizes = [
            (node["inputs"].get("width"), node["inputs"].get("height"))
            for node in graph.values()
            if node["class_type"] == "EmptyLatentImage"
        ]
        if len(sizes) != 1 or sizes[0][0] != 2 * sizes[0][1]:
            raise GenerationError("全景模式需要一个宽为高两倍的 EmptyLatentImage")
    return {kind: found[kind][0] for kind in expected}


def _node(kind: str, **inputs: Any) -> dict:
    return {"class_type": kind, "inputs": inputs}


def _size(width: int, height: int) -> None:
    if width % 8 or height % 8:
        raise GenerationError("宽高必须是 8 的倍数")


def text_to_image(model, prompt, negative, width, height, seed, steps) -> dict:
    _size(width, height)
    return {
        "1": _node("CheckpointLoaderSimple", ckpt_name=model),
        "3": _node("CLIPTextEncode", text=prompt, clip=["1", 1]),
        "4": _node("CLIPTextEncode", text=negative, clip=["1", 1]),
        "5": _node("EmptyLatentImage", width=width, height=height, batch_size=1),
        "7": _node(
            "KSampler",
            model=["1", 0],
            seed=seed,
            steps=steps,
            cfg=7.0,
            sampler_name="euler",
            scheduler="normal",
            positive=["3", 0],
            negative=["4", 0],
            latent_image=["5", 0],
            denoise=1.0,
        ),
        "8": _node("VAEDecode", samples=["7", 0], vae=["1", 2]),
        "10": _node("SaveImage", images=["8", 0], filename_prefix="MRelay/still"),
    }


def inpaint(model, image, mask, prompt, negative, strength, seed, steps) -> dict:
    return {
        "1": _node("CheckpointLoaderSimple", ckpt_name=model),
        "2": _node("LoadImage", image=image),
        "3": _node("CLIPTextEncode", text=prompt, clip=["1", 1]),
        "4": _node("CLIPTextEncode", text=negative, clip=["1", 1]),
        "5": _node("VAEEncodeForInpaint", pixels=["2", 0], vae=["1", 2], mask=["6", 0], grow_mask_by=6),
        "6": _node("LoadImageMask", image=mask, channel="red"),
        "7": _node(
            "KSampler",
            model=["1", 0],
            seed=seed,
            steps=steps,
            cfg=7.0,
            sampler_name="euler",
            scheduler="normal",
            positive=["3", 0],
            negative=["4", 0],
            latent_image=["5", 0],
            denoise=strength,
        ),
        "8": _node("VAEDecode", samples=["7", 0], vae=["1", 2]),
        "9": _node(
            "ImageCompositeMasked",
            destination=["2", 0],
            source=["8", 0],
            mask=["6", 0],
            x=0,
            y=0,
            resize_source=True,
        ),
        "10": _node("SaveImage", images=["9", 0], filename_prefix="MRelay/still"),
    }


def image_to_video(model, image, width, height, frames, fps, seed, steps) -> dict:
    _size(width, height)
    return {
        "1": _node("ImageOnlyCheckpointLoader", ckpt_name=model),
        "2": _node("LoadImage", image=image),
        "3": _node(
            "SVD_img2vid_Conditioning",
            clip_vision=["1", 1],
            init_image=["2", 0],
            vae=["1", 2],
            width=width,
            height=height,
            video_frames=frames,
            motion_bucket_id=127,
            fps=fps,
            augmentation_level=0.0,
        ),
        "4": _node("VideoLinearCFGGuidance", model=["1", 0], min_cfg=1.0),
        "7": _node(
            "KSampler",
            model=["4", 0],
            seed=seed,
            steps=steps,
            cfg=2.5,
            sampler_name="euler",
            scheduler="karras",
            positive=["3", 0],
            negative=["3", 1],
            latent_image=["3", 2],
            denoise=1.0,
        ),
        "8": _node("VAEDecode", samples=["7", 0], vae=["1", 2]),
        "9": _node("CreateVideo", images=["8", 0], fps=float(fps)),
        "10": _node("SaveVideo", video=["9", 0], filename_prefix="MRelay/movie", format="mp4", codec="h264"),
    }


def image_to_glb(model, image, seed, steps, resolution) -> dict:
    return {
        "1": _node("ImageOnlyCheckpointLoader", ckpt_name=model),
        "2": _node("LoadImage", image=image),
        "3": _node("ModelSamplingAuraFlow", model=["1", 0], shift=1.0),
        "4": _node("EmptyLatentHunyuan3Dv2", resolution=4096, batch_size=1),
        "5": _node("CLIPVisionEncode", clip_vision=["1", 1], image=["2", 0], crop="center"),
        "6": _node("Hunyuan3Dv2Conditioning", clip_vision_output=["5", 0]),
        "7": _node(
            "KSampler",
            model=["3", 0],
            seed=seed,
            steps=steps,
            cfg=5.0,
            sampler_name="euler",
            scheduler="normal",
            positive=["6", 0],
            negative=["6", 1],
            latent_image=["4", 0],
            denoise=1.0,
        ),
        "8": _node(
            "VAEDecodeHunyuan3D",
            samples=["7", 0],
            vae=["1", 2],
            num_chunks=8000,
            octree_resolution=resolution,
        ),
        "9": _node("VoxelToMesh", voxel=["8", 0], algorithm="surface net", threshold=0.6),
        "10": _node("SaveGLB", mesh=["9", 0], filename_prefix="MRelay/model"),
    }


def first_last_video(
    unet,
    text_encoder,
    vae,
    clip_vision,
    start,
    end,
    prompt,
    negative,
    width,
    height,
    frames,
    fps,
    seed,
    steps,
) -> dict:
    _size(width, height)
    if frames < 5 or (frames - 1) % 4:
        raise GenerationError("首尾帧视频的帧数需为 4n+1，且不少于 5")
    return {
        "1": _node("UNETLoader", unet_name=unet, weight_dtype="default"),
        "2": _node("CLIPLoader", clip_name=text_encoder, type="wan"),
        "3": _node("VAELoader", vae_name=vae),
        "4": _node("CLIPVisionLoader", clip_name=clip_vision),
        "5": _node("LoadImage", image=start),
        "6": _node("LoadImage", image=end),
        "7": _node("CLIPVisionEncode", clip_vision=["4", 0], image=["5", 0], crop="center"),
        "8": _node("CLIPVisionEncode", clip_vision=["4", 0], image=["6", 0], crop="center"),
        "9": _node("CLIPTextEncode", text=prompt, clip=["2", 0]),
        "10": _node("CLIPTextEncode", text=negative, clip=["2", 0]),
        "11": _node(
            "WanFirstLastFrameToVideo",
            positive=["9", 0],
            negative=["10", 0],
            vae=["3", 0],
            width=width,
            height=height,
            length=frames,
            batch_size=1,
            clip_vision_start_image=["7", 0],
            clip_vision_end_image=["8", 0],
            start_image=["5", 0],
            end_image=["6", 0],
        ),
        "12": _node("ModelSamplingSD3", model=["1", 0], shift=5.0),
        "13": _node(
            "KSampler",
            model=["12", 0],
            seed=seed,
            steps=steps,
            cfg=5.0,
            sampler_name="uni_pc",
            scheduler="simple",
            positive=["11", 0],
            negative=["11", 1],
            latent_image=["11", 2],
            denoise=1.0,
        ),
        "14": _node("VAEDecode", samples=["13", 0], vae=["3", 0]),
        "15": _node("CreateVideo", images=["14", 0], fps=float(fps)),
        "16": _node("SaveVideo", video=["15", 0], filename_prefix="MRelay/flf", format="mp4", codec="h264"),
    }


def panorama(model, prompt, negative, width, height, seed, steps) -> dict:
    """Equirectangular sky: the still workflow at a 2:1 canvas, no extra nodes."""
    if width != 2 * height:
        raise GenerationError("全景图宽度须为高度的两倍")
    graph = text_to_image(model, prompt, negative, width, height, seed, steps)
    graph["10"]["inputs"]["filename_prefix"] = "MRelay/sky"
    return graph


def output_files(entry: Any, suffixes: Sequence[str]) -> list[dict]:
    found: list[dict] = []
    outputs = entry.get("outputs") if isinstance(entry, Mapping) else None
    for node in outputs.values() if isinstance(outputs, Mapping) else ():
        if not isinstance(node, Mapping):
            continue
        for group in node.values():
            if not isinstance(group, list):
                continue
            for item in group:
                name = item.get("filename") if isinstance(item, Mapping) else None
                if (
                    isinstance(name, str)
                    and "/" not in name
                    and "\\" not in name
                    and PurePosixPath(name).suffix.lower() in suffixes
                ):
                    found.append(dict(item))
    return found


def run_failed(entry: Any) -> bool:
    status = entry.get("status") if isinstance(entry, Mapping) else None
    return isinstance(status, Mapping) and status.get("status_str") == "error"


_MEDIA = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".webp": (),
}
_MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


def sniff(data: bytes, suffix: str) -> str:
    """Return the MIME type when the bytes really are the claimed PNG, JPEG or WebP."""
    suffix = suffix.lower()
    if suffix not in _MIME:
        raise GenerationError("请选择 PNG、JPEG 或 WebP 图片")
    if suffix == ".webp":
        matched = data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    else:
        matched = any(data.startswith(magic) for magic in _MEDIA[suffix])
    if not matched:
        raise GenerationError("图片内容与扩展名不一致")
    return _MIME[suffix]


def is_glb(data: bytes) -> bool:
    return (
        len(data) >= 12
        and data[:4] == b"glTF"
        and int.from_bytes(data[4:8], "little") == 2
        and int.from_bytes(data[8:12], "little") == len(data)
    )


def multipart(
    field: str, filename: str, data: bytes, content_type: str, boundary: str | None = None
) -> tuple[bytes, str]:
    if not NAME.fullmatch(filename):
        raise GenerationError("上传文件名无效")
    marker = boundary or secrets.token_hex(16)
    head = (
        f'--{marker}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: {content_type}\r\n\r\n"
    ).encode()
    return head + data + f"\r\n--{marker}--\r\n".encode(), f"multipart/form-data; boundary={marker}"


def stable_name(data: bytes, suffix: str) -> tuple[str, str]:
    """Content-derived boundary and name, so a preview hash matches the body sent later."""
    digest = hashlib.sha256(data).hexdigest()
    return f"mrelay_{digest[:16]}{suffix.lower()}", digest[32:64]


def tripo_multiview(tokens: Sequence[str]) -> bytes:
    if not 2 <= len(tokens) <= 4:
        raise GenerationError("多视图需要 2 至 4 张图")
    slots: list[Any] = [{"file_token": t} for t in tokens] + [""] * (4 - len(tokens))
    return json.dumps({"model": TRIPO_MODEL, "inputs": slots}, ensure_ascii=False).encode()


def tripo_create(kind: str, prompt: str = "", token: str = "") -> bytes:
    if kind == "text3d":
        body: dict[str, Any] = {"model": TRIPO_MODEL, "prompt": prompt}
    elif kind == "image3d":
        body = {"model": TRIPO_MODEL, "input": token}
    else:
        raise GenerationError("kind 只能为 text3d 或 image3d")
    return json.dumps(body, ensure_ascii=False).encode()


def check_create_body(body: bytes, token: str) -> None:
    """The derived create request may carry only the server file token and the fixed model."""
    data = json.loads(body)
    if set(data) != {"model", "input"} or data["model"] != TRIPO_MODEL or data["input"] != token:
        raise GenerationError("创建任务的请求体与预览不一致")


def service_reason(error: BaseException) -> str:
    """Short Chinese reason for a loopback probe or read that failed."""
    if isinstance(error, ConnectionRefusedError):
        return "连接被拒绝"
    if isinstance(error, TimeoutError):
        return "连接超时"
    if isinstance(error, PermissionError):
        return f"未放行：{error}"[:120]
    return f"无响应：{type(error).__name__}"
