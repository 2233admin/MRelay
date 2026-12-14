"""Tripo v3. No credentials, signed URLs or response bodies in job logs."""
import json
import os
from pathlib import Path
import re
import secrets
import struct
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request


class TaskFailed(Exception):
    """Terminal server response."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def _open(req):
    try:
        return build_opener(_NoRedirect()).open(req, timeout=90)
    except HTTPError as exc:
        exc.close()
        raise RuntimeError(f"Tripo HTTP {exc.code}") from None
    except (URLError, OSError):
        raise RuntimeError("Tripo 连接失败，请检查网络和服务区域") from None


def _api(route, body=None, mime="application/json"):
    key = os.getenv("TRIPO_API_KEY", "").strip()
    if not key or not key.isascii() or not key.isprintable():
        raise ValueError("请先设置有效的 TRIPO_API_KEY")
    region = os.getenv("TRIPO_REGION", "global").lower()
    if region not in ("cn", "global"):
        raise ValueError("TRIPO_REGION 只能为 cn 或 global")
    domain = "com" if region == "cn" else "ai"
    req = Request(f"https://openapi.tripo3d.{domain}/v3/{route}", body,
                  {"Authorization": "Bearer " + key, "Content-Type": mime})
    with _open(req) as response:
        payload = json.loads(response.read(1024 * 1024))
    if payload.get("code") != 0:
        code = payload.get("code")
        raise RuntimeError(f"Tripo API 返回错误 {code if isinstance(code, int) else '?'}")
    return payload["data"]


def _upload(source):
    path = Path(source)
    ext = path.suffix.lower()
    fmt = {".jpg": "jpeg", ".jpeg": "jpeg", ".png": "png", ".webp": "webp"}.get(ext)
    if not fmt or not path.is_file():
        raise ValueError("请选择 PNG、JPEG 或 WebP 文件")
    with path.open("rb") as stream:
        data = stream.read(20 * 1024 * 1024 + 1)
    if len(data) > 20 * 1024 * 1024:
        raise ValueError("图片请控制在 20 MB 以内")
    if not {"png": data.startswith(b"\x89PNG\r\n\x1a\n"),
            "jpeg": data.startswith(b"\xff\xd8\xff"),
            "webp": data.startswith(b"RIFF") and data[8:12] == b"WEBP"}[fmt]:
        raise ValueError("图片格式与扩展名不匹配")
    boundary = secrets.token_hex(20)
    header = (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
              f'filename="source{ext}"\r\nContent-Type: image/{fmt}\r\n\r\n')
    body = header.encode() + data + f"\r\n--{boundary}--\r\n".encode()
    return _api("files", body, f"multipart/form-data; boundary={boundary}")["file_token"]


def create(kind, prompt, source):
    payload = {"model": "v3.1-20260211"}
    if kind == "text3d" and prompt.strip():
        route = "text-to-model"
        payload["prompt"] = prompt.strip()
    elif kind == "image3d":
        route = "image-to-model"
        payload["input"] = _upload(source)
    else:
        raise ValueError("请检查任务类型及提示词")
    data = _api("generation/" + route, json.dumps(payload).encode())
    task = data["task_id"]
    if not isinstance(task, str) or not task:
        raise RuntimeError("Tripo 未返回任务编号")
    return task


def _download(url, target):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username is not None:
        raise ValueError("Tripo 下载地址无效")
    temp = None
    try:
        with _open(Request(url)) as response, NamedTemporaryFile(
                dir=target.parent, delete=False) as f:
            temp = Path(f.name)
            header = response.read(12)
            if len(header) != 12 or header[:8] != b"glTF\x02\x00\x00\x00":
                raise ValueError("下载结果不是 GLB 2.0")
            size = struct.unpack("<I", header[8:])[0]
            if not 20 <= size <= 1024**3:
                raise ValueError("GLB 大小异常或超过本地 1 GiB 上限")
            f.write(header)
            while chunk := response.read(1024**2):
                if f.tell() + len(chunk) > size:
                    raise ValueError("GLB 长度异常")
                f.write(chunk)
            if f.tell() != size:
                raise ValueError("GLB 下载不完整")
        temp.replace(target)
    finally:
        if temp:
            temp.unlink(missing_ok=True)


def poll(task_id, destination):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,150}", task_id):
        raise ValueError("任务编号无效")
    data = _api("tasks/" + task_id)
    status = data["status"]
    if status in ("failed", "cancelled", "canceled", "expired", "banned"):
        raise TaskFailed(f"Tripo 任务终止 ({status})")
    if data.get("files_expired"):
        raise TaskFailed("Tripo 结果已过期")
    if status != "success":
        return False
    _download(data["output"]["model_url"], Path(destination))
    return True
