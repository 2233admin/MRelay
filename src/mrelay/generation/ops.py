"""Generation operations. Results go under <project>/generation/<task>/.

`host` is any object with egress_policy(), project_root(), comfy_port(), abspath(value).
Operators receive the Blender context; tests pass a fake host as the context.
"""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from ..core import egress
from ..core.ops import REGISTRY, Operation, Param, Result, inside
from . import capabilities, cloud, comfy, llm, logic

TASK = re.compile(r"\d{8}_\d{6}_[0-9a-f]{8}")
SUFFIXES = {
    "image": (".png", ".jpg", ".jpeg", ".webp"),
    "video": (".mp4", ".webm"),
    "glb": (".glb",),
}
FAMILY = {
    "image": "image",
    "inpaint": "image",
    "video": "video",
    "glb": "glb",
    "first_last": "video",
    "panorama": "image",
}
SYSTEM_PROMPT = (
    "You expand a short idea into one detailed prompt for an image or video generation model. "
    "Reply with the prompt text only, in the language of the input."
)


def _root(host: Any) -> Path:
    return host.project_root().resolve()


def _new_task(host: Any) -> Path:
    folder = _root(host) / "generation" / (datetime.now().strftime("%Y%m%d_%H%M%S_") + secrets.token_hex(4))
    folder.mkdir(parents=True, exist_ok=False)
    return folder


def _task(host: Any, name: str) -> Path:
    if not TASK.fullmatch(name):
        raise ValueError("任务编号无效")
    folder = _root(host) / "generation" / name
    if not folder.is_dir():
        raise ValueError("找不到任务目录")
    return folder


def _file(host: Any, value: str, label: str) -> Path:
    path = Path(host.abspath(value)).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"{label}不是文件")
    if path.stat().st_size > comfy.MAX_UPLOAD:
        raise ValueError(f"{label}超过 64 MiB")
    return path


def _save(host: Any, path: Path, data: bytes) -> None:
    inside(path, _root(host))
    path.write_bytes(data)


def _write_task(host: Any, folder: Path, **fields: Any) -> None:
    _save(host, folder / "task.json", json.dumps(fields, ensure_ascii=False, indent=2).encode("utf-8"))


def _read_task(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "task.json").read_text(encoding="utf-8"))


def _text(value: str, label: str, *, required: bool) -> str:
    text = value.strip()
    if (required and not text) or len(text) > logic.MAX_TEXT:
        raise ValueError(f"{label}需为 {'1 至 ' if required else '至多 '}{logic.MAX_TEXT} 字符")
    return text


def _checkpoint(host: Any, node: str, model: str) -> str:
    if model not in comfy.checkpoints(host.egress_policy(), host.comfy_port(), node):
        raise ValueError("模型不在本机 ComfyUI 的列表中，请先确认模型名")
    return model


def _submit(host: Any, kind: str, graph: dict) -> Result:
    logic.validate_workflow(graph)
    prompt_id = comfy.submit(host.egress_policy(), host.comfy_port(), graph)
    folder = _new_task(host)
    _write_task(host, folder, backend="comfy", kind=kind, prompt_id=prompt_id, status="remote")
    _save(host, folder / "workflow.json", json.dumps(graph, ensure_ascii=False, indent=2).encode("utf-8"))
    return Result(
        True,
        f"已提交到本机 ComfyUI · {folder.name}",
        {"task": folder.name, "kind": kind, "prompt_id": prompt_id},
    )


def _upload(host: Any, path: Path) -> str:
    return comfy.upload(host.egress_policy(), host.comfy_port(), path.read_bytes(), path.suffix)


def _image(host: Any, v: dict) -> Result:
    _checkpoint(host, "CheckpointLoaderSimple", v["model"])
    graph = logic.text_to_image(
        v["model"],
        _text(v["prompt"], "提示词", required=True),
        _text(v["negative"], "负面词", required=False),
        v["width"],
        v["height"],
        v["seed"],
        v["steps"],
    )
    return _submit(host, "image", graph)


def _inpaint(host: Any, v: dict) -> Result:
    _checkpoint(host, "CheckpointLoaderSimple", v["model"])
    prompt = _text(v["prompt"], "提示词", required=True)
    source = _upload(host, _file(host, v["source"], "原图"))
    mask = _upload(host, _file(host, v["mask"], "蒙版"))
    graph = logic.inpaint(
        v["model"],
        source,
        mask,
        prompt,
        _text(v["negative"], "负面词", required=False),
        v["strength"],
        v["seed"],
        v["steps"],
    )
    return _submit(host, "inpaint", graph)


def _video(host: Any, v: dict) -> Result:
    _checkpoint(host, "ImageOnlyCheckpointLoader", v["model"])
    source = _upload(host, _file(host, v["source"], "原图"))
    graph = logic.image_to_video(
        v["model"], source, v["width"], v["height"], v["frames"], v["fps"], v["seed"], v["steps"]
    )
    return _submit(host, "video", graph)


def _glb(host: Any, v: dict) -> Result:
    _checkpoint(host, "ImageOnlyCheckpointLoader", v["model"])
    source = _upload(host, _file(host, v["source"], "原图"))
    graph = logic.image_to_glb(v["model"], source, v["seed"], v["steps"], v["resolution"])
    return _submit(host, "glb", graph)


def _first_last(host: Any, v: dict) -> Result:
    for node, value in (
        ("UNETLoader", v["unet"]),
        ("CLIPLoader", v["text_encoder"]),
        ("VAELoader", v["vae"]),
        ("CLIPVisionLoader", v["clip_vision"]),
    ):
        _checkpoint(host, node, value)
    prompt = _text(v["prompt"], "提示词", required=True)
    start = _upload(host, _file(host, v["source"], "首帧"))
    end = _upload(host, _file(host, v["end"], "尾帧"))
    graph = logic.first_last_video(
        v["unet"],
        v["text_encoder"],
        v["vae"],
        v["clip_vision"],
        start,
        end,
        prompt,
        _text(v["negative"], "负面词", required=False),
        v["width"],
        v["height"],
        v["frames"],
        v["fps"],
        v["seed"],
        v["steps"],
    )
    return _submit(host, "first_last", graph)


def _panorama(host: Any, v: dict) -> Result:
    _checkpoint(host, "CheckpointLoaderSimple", v["model"])
    graph = logic.panorama(
        v["model"],
        _text(v["prompt"], "提示词", required=True),
        _text(v["negative"], "负面词", required=False),
        v["width"],
        v["height"],
        v["seed"],
        v["steps"],
    )
    return _submit(host, "panorama", graph)


def _custom(host: Any, v: dict) -> Result:
    path = _file(host, v["workflow"], "工作流")
    if path.stat().st_size > logic.MAX_WORKFLOW:
        raise ValueError("工作流文件超过 1 MiB")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, OSError):
        raise ValueError("工作流不是有效的 JSON 文件") from None
    graph = logic.validate_workflow(raw)
    ids = logic.check_mode(graph, v["mode"])
    if v["mode"] == "first_last":
        starts = sorted((i for i, node in graph.items() if node["class_type"] == "LoadImage"), key=int)
        if not v["source"] or not v["end_source"]:
            raise ValueError("该模式需要首帧与尾帧原图")
        graph[starts[0]]["inputs"]["image"] = _upload(host, _file(host, v["source"], "首帧"))
        graph[starts[1]]["inputs"]["image"] = _upload(host, _file(host, v["end_source"], "尾帧"))
    elif "LoadImage" in ids:
        if not v["source"]:
            raise ValueError("该模式需要原图")
        graph[ids["LoadImage"]]["inputs"]["image"] = _upload(host, _file(host, v["source"], "原图"))
    if "LoadImageMask" in ids:
        if not v["mask"]:
            raise ValueError("该模式需要蒙版")
        graph[ids["LoadImageMask"]]["inputs"]["image"] = _upload(host, _file(host, v["mask"], "蒙版"))
    return _submit(host, v["mode"], graph)


def _done(folder: Path, task: dict[str, Any], host: Any) -> Result:
    target = folder / task["result"]
    return Result(True, f"已入库 · {target.name}", {"path": target.relative_to(_root(host)).as_posix()})


def _fetch(host: Any, v: dict) -> Result:
    folder = _task(host, v["task"])
    task = _read_task(folder)
    if task.get("backend") != "comfy":
        raise ValueError("该任务不是本机 ComfyUI 任务")
    if task.get("status") == "done":
        return _done(folder, task, host)
    policy, port = host.egress_policy(), host.comfy_port()
    entry = comfy.history(policy, port, task["prompt_id"])
    if entry is None:
        return Result(True, "任务仍在运行，请稍后再查", {"status": "pending"})
    kind = task["kind"]
    items = logic.output_files(entry, SUFFIXES[FAMILY[kind]])
    if not items:
        raise ValueError("任务未提供可下载的结果，请检查 ComfyUI 输出")
    suffix = Path(items[0]["filename"]).suffix.lower()
    data = comfy.fetch(policy, port, items[0])
    if FAMILY[kind] == "glb":
        if not logic.is_glb(data):
            raise ValueError("结果不是完整的 GLB 2.0")
    elif FAMILY[kind] == "image":
        logic.sniff(data, suffix)
    target = folder / f"result{suffix}"
    _save(host, target, data)
    task = {**task, "status": "done", "result": target.name}
    _write_task(host, folder, **task)
    return _done(folder, task, host)


def _api_key() -> str:
    key = os.environ.get("TRIPO_API_KEY", "")
    if not key.strip():
        raise ValueError("请先在环境变量 TRIPO_API_KEY 中设置 Tripo 密钥")
    return key


def _source_or_none(host: Any, v: dict) -> Path | None:
    return _file(host, v["source"], "输入图片") if v["source"] else None


def _view_sources(host: Any, v: dict) -> list[Path]:
    return [
        _file(host, v[key], "视图图片")
        for key in ("source", "source_2", "source_3", "source_4")
        if v.get(key)
    ]


def _more_consents(raw: str) -> list[egress.Consent]:
    try:
        items = json.loads(raw or "[]")
    except ValueError:
        raise ValueError("more_consents 需为 JSON 数组") from None
    if not isinstance(items, list) or not all(isinstance(i, dict) for i in items):
        raise ValueError("more_consents 需为 JSON 对象数组")
    try:
        return [egress.Consent("POST", i["host"], i["path"], i["sha256"]) for i in items]
    except KeyError:
        raise ValueError("more_consents 缺少 host、path 或 sha256") from None


def _cloud_preview(host: Any, v: dict) -> Result:
    preview, _ = cloud.build(
        v["region"],
        v["kind"],
        prompt=v["prompt"],
        source=_source_or_none(host, v),
        sources=_view_sources(host, v),
    )
    policy = host.egress_policy()
    allowed = bool(policy.online_access()) and preview.host in policy.remote_hosts
    return Result(True, "请核对发送内容；确认后用“云端发送”提交", {**preview.as_dict(), "allowed": allowed})


def _cloud_send(host: Any, v: dict) -> Result:
    key = _api_key()
    consent = egress.Consent("POST", v["host"], v["path"], v["sha256"])
    task_id = cloud.send(
        host.egress_policy(),
        v["region"],
        v["kind"],
        prompt=v["prompt"],
        source=_source_or_none(host, v),
        consent=consent,
        api_key=key,
        sources=_view_sources(host, v),
        more=_more_consents(v["more_consents"]),
    )
    folder = _new_task(host)
    _write_task(
        host, folder, backend="cloud", kind=v["kind"], region=v["region"], task_id=task_id, status="remote"
    )
    return Result(True, f"已提交 Tripo 任务 · {folder.name}", {"task": folder.name, "task_id": task_id})


def _cloud_fetch(host: Any, v: dict) -> Result:
    folder = _task(host, v["task"])
    task = _read_task(folder)
    if task.get("backend") != "cloud":
        raise ValueError("该任务不是云端任务")
    if task.get("status") == "done":
        return _done(folder, task, host)
    policy = host.egress_policy()
    model_url = cloud.poll(policy, task["region"], task["task_id"], api_key=_api_key())
    if model_url is None:
        return Result(True, "任务仍在运行，请稍后再查", {"status": "pending"})
    data = cloud.download(policy, model_url)
    target = folder / "result.glb"
    _save(host, target, data)
    task = {**task, "status": "done", "result": target.name}
    _write_task(host, folder, **task)
    return _done(folder, task, host)


def _list_models(host: Any, v: dict) -> Result:
    policy = host.egress_policy()
    readers = {
        "image": ("图像模型", lambda: comfy.checkpoints(policy, host.comfy_port(), "CheckpointLoaderSimple")),
        "video": (
            "视频模型",
            lambda: comfy.checkpoints(policy, host.comfy_port(), "ImageOnlyCheckpointLoader"),
        ),
        "llm": ("本机 LLM", lambda: llm.models(policy, host.llm_port())),
    }
    found: dict[str, list[str]] = {}
    errors: list[str] = []
    for key, (label, read) in readers.items():
        try:
            found[key] = read()
        except Exception as error:
            found[key] = []
            errors.append(f"{label}：{logic.service_reason(error)}")
    counts = " · ".join(f"{readers[k][0]} {len(found[k])} 个" for k in readers)
    return Result(not errors, "；".join([counts, *errors]), {"models": found})


# Windows takes about 2 s to refuse a closed loopback port; a shorter limit reports it as timed out.
PROBE_TIMEOUT = 3.0


def _check_services(host: Any, v: dict) -> Result:
    policy = host.egress_policy()
    names = {host.comfy_port(): "ComfyUI", host.llm_port(): "本机 LLM"}
    rows = []
    for port in sorted(policy.loopback_ports):
        try:
            answer = egress.request(
                policy,
                "GET",
                f"http://127.0.0.1:{port}/",
                feature="service.check",
                timeout=PROBE_TIMEOUT,
                max_bytes=1 << 20,
            )
            reachable, reason = True, f"HTTP {answer.status}"
        except Exception as error:
            reachable, reason = False, logic.service_reason(error)
        rows.append(
            {"port": port, "service": names.get(port, "登记端口"), "reachable": reachable, "reason": reason}
        )
    summary = "；".join(
        f"{r['port']} {r['service']} {'可达' if r['reachable'] else r['reason']}" for r in rows
    )
    up = sum(r["reachable"] for r in rows)
    return Result(True, f"可达 {up}/{len(rows)} · {summary}", {"services": rows})


def _optimize(host: Any, v: dict) -> Result:
    text = _text(v["prompt"], "提示词", required=True)
    if v["remote"]:
        policy = host.egress_policy()
        url = host.llm_remote_url()
        if not url:
            raise ValueError("请在偏好设置中填写远程 LLM 地址")
        if not llm.remote_allowed(policy, url):
            raise ValueError("远程模型需在偏好设置中加入外网白名单并开启“对话”长期许可")
        key = os.environ.get(host.llm_remote_key_env(), "")
        answer = llm.remote_chat(
            policy, url, key, model=v["model"], system=SYSTEM_PROMPT, user=text, max_tokens=512
        )
    else:
        answer = llm.chat(
            host.egress_policy(),
            host.llm_port(),
            model=v["model"],
            system=SYSTEM_PROMPT,
            user=text,
            max_tokens=512,
        )
    return Result(True, "已生成优化提示词，可编辑后使用", {"prompt": answer})


WORKFLOW = Param(
    "workflow", "path", "ComfyUI API 格式工作流 JSON（只作数据读取）", required=True, subtype="FILE_PATH"
)
MODE = Param("mode", "enum", "输出模式", default="image", choices=tuple(logic.MODES))
MASK_OPT = Param("mask", "path", "蒙版（局部重绘模式必填）", default="", subtype="FILE_PATH")
PROMPT = Param("prompt", "str", "提示词", default="")
NEGATIVE = Param("negative", "str", "负面词", default="")
MODEL = Param("model", "str", "检查点（本机 ComfyUI 中的文件名）", required=True)
SOURCE = Param("source", "path", "输入图片", required=True, subtype="FILE_PATH")
SOURCE_OPT = Param("source", "path", "输入图片（图生 3D 必填）", default="", subtype="FILE_PATH")
MASK = Param("mask", "path", "蒙版（白色为重绘区域）", required=True, subtype="FILE_PATH")
WIDTH = Param("width", "int", "宽", default=512, min=128, max=2048)
HEIGHT = Param("height", "int", "高", default=512, min=128, max=2048)
SEED = Param("seed", "int", "种子", default=42, min=0, max=2**31 - 1)
STEPS = Param("steps", "int", "步数", default=20, min=1, max=100)
STRENGTH = Param("strength", "float", "重绘强度", default=0.7, min=0.01, max=1.0)
FRAMES = Param("frames", "int", "生成帧数", default=14, min=2, max=25)
FPS = Param("fps", "int", "帧率", default=6, min=1, max=30)
RESOLUTION = Param("resolution", "int", "网格分辨率", default=192, min=64, max=512)
TASK_NAME = Param("task", "str", "任务目录名", required=True)
KIND = Param("kind", "enum", "类型", default="image3d", choices=("image3d", "text3d", "multiview"))
SOURCE_2 = Param("source_2", "path", "第 2 张视图（多视图）", default="", subtype="FILE_PATH")
SOURCE_3 = Param("source_3", "path", "第 3 张视图（多视图）", default="", subtype="FILE_PATH")
SOURCE_4 = Param("source_4", "path", "第 4 张视图（多视图）", default="", subtype="FILE_PATH")
MORE_CONSENTS = Param("more_consents", "str", "其余上传的预览确认（JSON 数组）", default="[]")
END_SOURCE = Param("end_source", "path", "尾帧原图（首尾帧模式必填）", default="", subtype="FILE_PATH")
END = Param("end", "path", "尾帧图片", required=True, subtype="FILE_PATH")
UNET = Param("unet", "str", "扩散模型（本机 ComfyUI 中的文件名）", required=True)
TEXT_ENCODER = Param("text_encoder", "str", "文本编码器（CLIP 文件名）", required=True)
VAE = Param("vae", "str", "VAE 文件名", required=True)
CLIP_VISION = Param("clip_vision", "str", "CLIP 视觉模型文件名", required=True)
FLF_FRAMES = Param("frames", "int", "帧数（4n+1）", default=33, min=5, max=81)
PANO_WIDTH = Param("width", "int", "宽（须为高的两倍）", default=2048, min=256, max=4096)
PANO_HEIGHT = Param("height", "int", "高", default=1024, min=128, max=2048)
REGION = Param("region", "enum", "区域", default="global", choices=("global", "cn"))


def _host(context: Any) -> Any:
    if hasattr(context, "egress_policy"):
        return context
    from ..blender import prefs

    return prefs


def _op(ident: str, label: str, description: str, run, params=(), agent: bool = True) -> None:
    REGISTRY.add(
        Operation(
            id=ident,
            label=label,
            description=description,
            run=lambda context, values, f=run: f(_host(context), values),
            params=tuple(params),
            undo=False,
            agent=agent,
        )
    )


_op(
    "generation.image",
    "文生图",
    "用本机 ComfyUI 的检查点生成图片，结果稍后用 generation.fetch 入库",
    _image,
    (PROMPT, NEGATIVE, MODEL, WIDTH, HEIGHT, SEED, STEPS),
)
_op(
    "generation.inpaint",
    "局部重绘",
    "用本机 ComfyUI 按蒙版重绘项目目录内的图片",
    _inpaint,
    (SOURCE, MASK, PROMPT, NEGATIVE, MODEL, STRENGTH, SEED, STEPS),
)
_op(
    "generation.image_to_video",
    "图生视频",
    "用本机 SVD 检查点把图片生成短视频",
    _video,
    (SOURCE, MODEL, WIDTH, HEIGHT, FRAMES, FPS, SEED, STEPS),
)
_op(
    "generation.image_to_glb",
    "图生 3D",
    "用本机 Hunyuan 检查点把图片生成 GLB",
    _glb,
    (SOURCE, MODEL, RESOLUTION, SEED, STEPS),
)
_op(
    "generation.first_last_video",
    "首尾帧视频",
    "用本机 Wan 首尾帧模型（扩散模型、文本编码器、VAE、CLIP 视觉）在两张图之间生成视频",
    _first_last,
    (
        SOURCE,
        END,
        UNET,
        TEXT_ENCODER,
        VAE,
        CLIP_VISION,
        PROMPT,
        NEGATIVE,
        WIDTH,
        HEIGHT,
        FLF_FRAMES,
        FPS,
        SEED,
        STEPS,
    ),
)
_op(
    "generation.panorama",
    "全景天空生成",
    "用本机检查点生成 2:1 等距柱状全景图，结果可交给 lookdev.make_environment 修缝并设为环境",
    _panorama,
    (MODEL, PROMPT, NEGATIVE, PANO_WIDTH, PANO_HEIGHT, SEED, STEPS),
)
_op(
    "generation.optimize_prompt",
    "提示词优化",
    "把短提示词扩写成详细提示词；走本机 LLM，或在白名单与对话长期许可下走远程 OpenAI 兼容服务。只返回文字",
    _optimize,
    (
        Param("prompt", "str", "原始提示词", required=True),
        Param("model", "str", "模型 id（本机或远程服务中的名称）", default=""),
        Param("remote", "bool", "使用远程服务（需偏好设置中的长期许可）", default=False),
    ),
)
_op("generation.fetch", "查询本机任务", "查询 ComfyUI 任务，完成后把结果存入任务目录", _fetch, (TASK_NAME,))
_op(
    "generation.cloud_preview",
    "云端生成预览",
    "列出将发送给 Tripo 的内容，不联网",
    _cloud_preview,
    (KIND, REGION, PROMPT, SOURCE_OPT, SOURCE_2, SOURCE_3, SOURCE_4),
    agent=False,
)
_op(
    "generation.cloud_send",
    "云端发送",
    "确认预览后发送到 Tripo；需要人工操作",
    _cloud_send,
    (
        KIND,
        REGION,
        PROMPT,
        SOURCE_OPT,
        SOURCE_2,
        SOURCE_3,
        SOURCE_4,
        MORE_CONSENTS,
        Param("host", "str", "预览中的主机", required=True),
        Param("path", "str", "预览中的路径", required=True),
        Param("sha256", "str", "预览中的内容 SHA256", required=True),
    ),
    agent=False,
)
_op(
    "generation.cloud_fetch",
    "查询云端任务",
    "查询 Tripo 任务，完成后下载 GLB 到任务目录",
    _cloud_fetch,
    (TASK_NAME,),
    agent=False,
)
_op(
    "generation.custom",
    "自定义工作流",
    "运行用户选择的 ComfyUI API 工作流；节点须在白名单内，且只含该模式需要的输入输出节点",
    _custom,
    (WORKFLOW, MODE, SOURCE_OPT, MASK_OPT, END_SOURCE),
    agent=False,
)
_op(
    "generation.list_models",
    "读取本机模型列表",
    "列出 ComfyUI 的图像与视频检查点和本机 LLM 的模型名，只读，只连接本机端口",
    _list_models,
)
_op(
    "generation.check_services",
    "检查本机服务",
    "逐个检查已登记的本机回环端口是否可达，只读，给出可达或原因",
    _check_services,
)


def _model_info(host: Any, v: dict) -> Result:
    """Capability of one model ID. Declared limits from the provider win over the built-in table."""
    info = capabilities.capability_of(v["model"], v["preset"])
    declared = v.get("declared") or "{}"
    try:
        extra = json.loads(declared)
    except ValueError:
        raise ValueError("declared 须为 JSON 对象") from None
    if not isinstance(extra, dict):
        raise ValueError("declared 须为 JSON 对象")
    for key in ("context_window", "max_output_tokens"):
        if type(extra.get(key)) is int and extra[key] > 0:
            info[key] = extra[key]
    summary = (
        f"{v['model']}：上下文 {info['context_window'] or '未知'}，"
        f"输出上限 {info['max_output_tokens'] or '未知'}，"
        f"图像输入 {'是' if info['vision'] else '否'}，"
        f"思考档位 {info['reasoning_label']}"
    )
    return Result(True, summary, {"capability": info})


def _test_connection(host: Any, v: dict) -> Result:
    """User-triggered check of the remote provider. Needs the human-set standing permission and an env key."""
    policy = host.egress_policy()
    url = host.llm_remote_url()
    if not url:
        raise ValueError("请在偏好设置中填写远程 LLM 地址")
    if not llm.remote_allowed(policy, url):
        raise ValueError("远程模型需在偏好设置中加入外网白名单并开启“对话”长期许可")
    env_name = host.llm_remote_key_env()
    key = os.environ.get(env_name, "")
    if not key:
        raise ValueError(f"环境变量 {env_name} 未设置（密钥不写入偏好设置）")
    models = llm.remote_models(policy, url, key)
    ids = [row["id"] for row in models]
    chosen = v["model"].strip()
    if chosen and chosen not in ids:
        return Result(False, f"连接正常，但模型 {chosen} 不在服务商列表中", {"count": len(ids)})
    capability = capabilities.capability_of(chosen or ids[0])
    for row in models:
        if row["id"] == (chosen or ids[0]):
            for key_name in ("context_window", "max_output_tokens"):
                if key_name in row:
                    capability[key_name] = row[key_name]
    return Result(
        True,
        f"连接正常：服务商返回 {len(ids)} 个模型",
        {"count": len(ids), "models": ids[:200], "capability": capability},
    )


REGISTRY.add(
    Operation(
        id="generation.model_info",
        label="模型能力",
        description="按模型编号查询上下文长度、输出上限、图像输入与思考档位（内置表与服务商声明）",
        params=(
            Param("model", "str", "模型编号", required=True),
            Param("preset", "str", "思考档位预设，auto 为按编号匹配", default="auto"),
            Param("declared", "str", "服务商声明的限制（JSON 对象，可省略）", default=""),
        ),
        run=lambda context, values: _model_info(None, values),
        undo=False,
        agent=True,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="generation.test_connection",
        label="测试远程连接",
        description="人工触发：请求远程服务商的模型列表并检查所选模型，密钥只从环境变量读取",
        params=(Param("model", "str", "要检查的模型编号（留空取第一个）", default=""),),
        run=lambda context, values: _test_connection(_host(context), values),
        undo=False,
        agent=False,
        effect="readonly",
    )
)
