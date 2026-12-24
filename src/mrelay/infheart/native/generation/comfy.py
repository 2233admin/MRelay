# SPDX-License-Identifier: GPL-3.0-only
"""Loopback-only ComfyUI adapter. No proxies, redirects, model installs or custom nodes."""
from http.client import HTTPConnection
import json
from pathlib import Path
import re
from urllib.parse import urlencode
from uuid import uuid4


def _request(route, body=None, content_type="application/json", binary=False):
    conn = HTTPConnection("127.0.0.1", 8192, timeout=15)
    try:
        conn.request("POST" if body is not None else "GET", route, body,
                     {"Content-Type": content_type})
        res = conn.getresponse()
        if res.status != 200:
            detail = res.read(500).decode("utf8", errors="replace")
            raise ValueError(f"ComfyUI HTTP {res.status} · {detail}")
        limit = (256 if binary else 8) * 1024 * 1024
        raw = res.read(limit + 1)
        if len(raw) > limit:
            raise ValueError("本地结果过大，请从 ComfyUI 输出目录获取")
        return raw if binary else json.loads(raw)
    finally:
        conn.close()


def models():
    regular, video = [], []
    for key, items in (("CheckpointLoaderSimple", regular), ("ImageOnlyCheckpointLoader", video)):
        info = _request("/object_info/" + key)
        if key in info:
            definition = info[key]["input"]["required"]["ckpt_name"]
            names = definition[0] if isinstance(definition[0], list) else definition[1].get("options", [])
            items.extend(n for n in names if isinstance(n, str) and n)
    return regular, video


def upload(path):
    file = Path(path)
    suffix = file.suffix.lower()
    if not file.is_file() or suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        raise ValueError("请选择 PNG、JPEG 或 WebP 文件")
    if file.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("输入图片超过 64 MiB")
    marker = uuid4().hex
    header = (f'--{marker}\r\nContent-Disposition: form-data; name="image"; '
              f'filename="mrelay_{uuid4().hex}{suffix}"\r\n'
              'Content-Type: application/octet-stream\r\n\r\n')
    response = _request("/upload/image", header.encode() + file.read_bytes() +
                        f"\r\n--{marker}--\r\n".encode(), "multipart/form-data; boundary=" + marker)
    return response["name"]


def graph(mode, model, prompt="", negative="", width=512, height=512, seed=0,
          steps=20, strength=0.7, image="", mask="", frames=14, fps=6):
    """Construct a fixed workflow. User text only enters node inputs."""
    if mode not in {"TEXT", "IMAGE", "MASK", "VIDEO"} or not model:
        raise ValueError("请先选择本地模型")
    nodes = {}

    def add(key, kind, **inputs):
        nodes[key] = {"class_type": kind, "inputs": inputs}

    if mode != "TEXT":
        add("2", "LoadImage", image=image)
    if mode == "VIDEO":
        add("1", "ImageOnlyCheckpointLoader", ckpt_name=model)
        add("3", "SVD_img2vid_Conditioning", clip_vision=["1", 1], init_image=["2", 0],
            vae=["1", 2], width=width, height=height, video_frames=frames, motion_bucket_id=127,
            fps=fps, augmentation_level=0.0)
        add("4", "VideoLinearCFGGuidance", model=["1", 0], min_cfg=1.0)
        add("7", "KSampler", model=["4", 0], seed=seed, steps=steps, cfg=2.5, sampler_name="euler",
            scheduler="karras", positive=["3", 0], negative=["3", 1], latent_image=["3", 2], denoise=1.0)
        add("8", "VAEDecode", samples=["7", 0], vae=["1", 2])
        add("9", "CreateVideo", images=["8", 0], fps=float(fps))
        add("10", "SaveVideo", video=["9", 0], filename_prefix="MRelay/movie", format="mp4", codec="h264")
        return nodes
    add("1", "CheckpointLoaderSimple", ckpt_name=model)
    add("3", "CLIPTextEncode", text=prompt, clip=["1", 1])
    add("4", "CLIPTextEncode", text=negative, clip=["1", 1])
    if mode == "TEXT":
        add("5", "EmptyLatentImage", width=width, height=height, batch_size=1)
    elif mode == "MASK":
        add("6", "LoadImageMask", image=mask, channel="red")
        add("5", "VAEEncodeForInpaint", pixels=["2", 0], vae=["1", 2], mask=["6", 0], grow_mask_by=6)
    else:
        add("5", "VAEEncode", pixels=["2", 0], vae=["1", 2])
    add("7", "KSampler", model=["1", 0], seed=seed, steps=steps, cfg=7.0, sampler_name="euler",
        scheduler="normal", positive=["3", 0], negative=["4", 0], latent_image=["5", 0],
        denoise=1.0 if mode == "TEXT" else strength)
    add("8", "VAEDecode", samples=["7", 0], vae=["1", 2])
    if mode == "MASK":
        add("9", "ImageCompositeMasked", destination=["2", 0], source=["8", 0], mask=["6", 0],
            x=0, y=0, resize_source=True)
    add("10", "SaveImage", images=["9" if mode == "MASK" else "8", 0], filename_prefix="MRelay/still")
    return nodes


def submit(**settings):
    if not settings["model"]:
        raise ValueError("请先刷新并选择模型")
    for key in ("image", "mask"):
        if settings.get(key):
            settings[key] = upload(settings[key])
    nodes = graph(**settings)
    answer = _request("/prompt", json.dumps({"prompt": nodes, "client_id": uuid4().hex}).encode())
    return answer["prompt_id"], nodes


def result(task_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", task_id):
        raise ValueError("任务编号无效")
    history = _request("/history/" + task_id).get(task_id)
    if not history:
        return None
    if history.get("status", {}).get("status_str") == "error":
        raise ValueError("ComfyUI 执行失败，请检查所选模型和服务日志")
    output = history.get("outputs", {}).get("10", {})
    for key in ("images", "videos", "gifs"):
        for item in output.get(key, []):
            suffix = Path(item["filename"]).suffix.lower()
            if suffix not in {".png", ".jpg", ".webp", ".mp4", ".webm"}:
                continue
            query = urlencode(dict(filename=item["filename"], subfolder=item.get("subfolder", ""), type="output"))
            return suffix, _request("/view?" + query, binary=True)
    raise ValueError("任务未提供可下载的图像或视频，请检查 ComfyUI 输出")
