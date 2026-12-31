# SPDX-License-Identifier: GPL-3.0-only
"""Libraries and models that are too big to ship: what there is, whose it is, and how it gets here.

A tool is one pinned file whose content is checked, fetched into the user's own folder when it is missing. A
copy the user already has is taken as it is. Whatever runs, runs in a process of its own without a window; a
program with a window does not get in here. Everything that uses a tool says in plain words what to do when it
is not there."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import shutil
import sys
import tempfile
import threading
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from urllib.parse import urljoin, urlsplit

import bpy

from ..core import egress, procenv
from ..core.ops import REGISTRY, Operation, Param, Result

STAMP = "mrelay-tool.json"
MOST = 512 * 1024 * 1024  # bytes a tool may take on the disk
PYPI = ("files.pythonhosted.org", "pypi.tuna.tsinghua.edu.cn")
FACES = ("huggingface.co", "hf-mirror.com")


@dataclass(frozen=True)
class Tool:
    does: str
    by: str
    licence: str
    page: str
    version: str
    urls: tuple[str, ...]  # the same file in several places, tried one after the other
    megabytes: int
    sha256: str  # of the file as it comes
    main: str  # what has to be there afterwards
    hosts: tuple[str, ...]  # it may be passed on to these and to what lies under them


def _here():
    machine = platform.machine().lower()
    return sys.platform, {"amd64": "x86_64"}.get(machine, machine)


def _wheel(wheels, **told):
    """The build of a library for this system, or a tool without an address where there is none."""
    path, megabytes, sha256 = wheels.get(_here(), ("", 0, ""))
    urls = tuple(f"https://{h}/packages/{path}" for h in PYPI) if path else ()
    return Tool(urls=urls, megabytes=megabytes, sha256=sha256, hosts=PYPI, **told)


def _model(path, more=(), **told):
    return Tool(urls=tuple(f"https://{h}/{path}" for h in FACES), hosts=(*FACES, "hf.co", *more), **told)


_ORT = {
    ("win32", "x86_64"): (
        "60/53/2bd2696fac19cf8ca55496a0bcfe431f3aff9579eabbb0e231dc238acf6f/"
        "onnxruntime_directml-1.24.4-cp313-cp313-win_amd64.whl",
        24,
        "2f1031cb2281e5b27cca9efe0b9399317c7286e4d226f7a79d4ab79bbd94d19e",
    ),
    ("linux", "x86_64"): (
        "7f/72/105ec27a78c5aa0154a7c0cd8c41c19a97799c3b12fc30392928997e3be3/"
        "onnxruntime-1.24.4-cp313-cp313-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
        17,
        "e30c972bc02e072911aabb6891453ec73795386c0af2b761b65444b8a4c4745f",
    ),
}
_DEPTH = "4472b7362082ad9968fee890ca0f1e5aca36b93d"
_CUT = "de15b22ba131738a16dff04aab8bdf8dc32e3ac1"
_NORMAL = "facesyntheticspubwedata.z6.web.core.windows.net"  # where its authors keep it
TOOLS = {
    "深度": _model(
        f"onnx-community/depth-anything-v2-small/resolve/{_DEPTH}/onnx/model.onnx",
        does="看一张图估远近（Depth Anything V2 Small）",
        by="Depth Anything 作者，ONNX 由 onnx-community 转",
        licence="Apache-2.0",
        page="https://huggingface.co/onnx-community/depth-anything-v2-small",
        version=_DEPTH,
        megabytes=95,
        sha256="afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c",
        main="model.onnx",
    ),
    "抠图": _model(
        f"onnx-community/BiRefNet_lite-ONNX/resolve/{_CUT}/onnx/model_fp16.onnx",
        does="从复杂背景里抠出主体（BiRefNet Lite）",
        by="BiRefNet 作者（ZhengPeng7），ONNX 由 onnx-community 转",
        licence="MIT",
        page="https://huggingface.co/onnx-community/BiRefNet_lite-ONNX",
        version=_CUT,
        megabytes=110,
        sha256="d39b897ceb16ae654c1731f3dba0cf9b368d9cae74b5a57459b455cc8bfec402",
        main="model_fp16.onnx",
    ),
    "法线": Tool(
        urls=(f"https://{_NORMAL}/iccv-2025/models/normal-model-vitb16_384.onnx",),
        hosts=(_NORMAL,),
        does="看一张图估每处朝哪边（DAViD Base）",
        by="Microsoft DAViD 作者",
        licence="MIT",
        page="https://github.com/microsoft/DAViD",
        version="iccv-2025",
        megabytes=429,
        sha256="3d37ecc812b6b50a09c514f3c8c8ad95da5cd6ae9b68c425bc52f1c9cd78c344",
        main="model.onnx",
    ),
    "ONNX": _wheel(
        _ORT if sys.version_info[:2] == (3, 13) else {},
        does="跑 ONNX 模型的库；Windows 上用显卡（DirectML，不挑牌子），没有显卡就用处理器",
        by="Microsoft",
        licence="MIT",
        page="https://github.com/microsoft/onnxruntime",
        version="1.24.4",
        main="onnxruntime/__init__.py",
    ),
}
_NOW: dict[str, str] = {}  # what a download that is going on, or went wrong, has to say


def busy(name):
    """Whether it is being downloaded right now."""
    return _NOW.get(name, "").startswith("正在")


def root():
    return Path.home() / ".mrelay" / "tools"


def _own_python(place):
    """The Python of an environment somebody pointed us to."""
    return next((p for p in (place / "Scripts/python.exe", place / "bin/python") if p.is_file()), None)


def _own_copy(name):
    """The folder somebody pointed us to for this tool, or None."""
    try:
        return json.loads((root() / name / STAMP).read_text("utf-8")).get("folder") or None
    except (OSError, ValueError, AttributeError):
        return None


def folder_of(name):
    """Where a tool lies: fetched by us, or the user's own copy; None if it is not there."""
    tool, home = TOOLS[name], root() / name
    if not (home / STAMP).is_file():
        return None
    try:
        place = Path(_own_copy(name) or home / tool.version[:12])
    except TypeError:
        return None
    return place if (place / tool.main).is_file() or (name == "ONNX" and _own_python(place)) else None


def model(name):
    """The file of a model, or how to get it."""
    if place := folder_of(name):
        return place / TOOLS[name].main
    raise ValueError(
        f"模型“{name}”还没有：vision.fetch name={name}（{TOOLS[name].megabytes} MB），"
        "或者请用户用 vision.use 指到已有的那份"
    )


def _stamp(home, told):
    """Written aside and put in place at once: half a note must never look like a tool."""
    home.mkdir(parents=True, exist_ok=True)
    part = home / f"{STAMP}.{os.getpid()}"
    part.write_text(json.dumps(told, ensure_ascii=False), "utf-8")
    part.replace(home / STAMP)


def unpack(raw, tool, home):
    """What was fetched into a folder of its own. All of it is checked before the first file is written."""
    if hashlib.sha256(raw).hexdigest() != tool.sha256:
        raise ValueError("下载的内容和登记的校验值对不上，没有安装")
    files = {tool.main: raw}
    if zipfile.is_zipfile(io.BytesIO(raw)):
        files = {}
        with zipfile.ZipFile(io.BytesIO(raw)) as packed:
            listed = [i for i in packed.infolist() if not i.is_dir()]
            if sum(i.file_size for i in listed) > MOST:
                raise ValueError("压缩包解开后太大，没有安装")
            for i in listed:
                path = PurePosixPath(i.filename)
                if path.is_absolute() or ".." in path.parts or "\\" in i.filename or ":" in i.filename:
                    raise ValueError(f"压缩包里有越界的路径，没有安装：{i.filename}")
                files[i.filename] = packed.read(i)
    place = home / tool.version[:12]
    home.mkdir(parents=True, exist_ok=True)
    part = Path(tempfile.mkdtemp(prefix="part-", dir=home))
    try:
        for name, data in files.items():
            (part / name).parent.mkdir(parents=True, exist_ok=True)
            (part / name).write_bytes(data)
        if place.exists():
            shutil.rmtree(place)
        part.rename(place)
    finally:
        shutil.rmtree(part, ignore_errors=True)
    _stamp(home, {"version": tool.version})


def _one(policy, url, hosts, more):
    for _ in range(5):
        host = urlsplit(url).hostname or ""
        if urlsplit(url).scheme != "https" or not any(host == h or host.endswith(f".{h}") for h in hosts):
            raise ValueError(f"下载被转到没登记的地方，停了：{host}")
        allowed = replace(policy, remote_hosts=policy.remote_hosts | {host})
        got = egress.request(allowed, "GET", url, feature="vision.fetch", timeout=60, max_bytes=MOST, **more)
        if got.status in (301, 302, 303, 307, 308):
            url = urljoin(url, got.headers.get("location", ""))
            continue
        if got.status != 200:
            raise ValueError(f"下载没成功，HTTP {got.status}")
        return got.body
    raise ValueError("下载一直被转走，停了")


def download(policy, tool, connect=None):
    """One pinned file. Asking for it is the word for these hosts and this file only; going online at all
    stays up to Blender's own switch, and every request is in the log."""
    if not tool.urls:
        raise ValueError("这个系统或这版 Python 没有现成的包；用 vision.use 指到你自己的环境")
    more, last = {"connect": connect} if connect else {}, None
    for url in tool.urls:
        try:
            return _one(policy, url, tool.hosts, more)
        except (ValueError, OSError) as error:
            last = error
    raise last


# ---------------------------------------------------------------- running something of theirs
def _shelf(name):
    """The folder this Python would take a library from, or None. It is not loaded for that."""
    return next(
        (p for p in map(Path, filter(None, sys.path)) if (p / name).is_dir() or (p / f"{name}.py").is_file()),
        None,
    )


def _shelves(*needs):
    """What another Python has to be told so that it finds these libraries too: Blender knows the ones that
    came with an extension, the bare Python beside it does not."""
    return {"PYTHONPATH": os.pathsep.join(dict.fromkeys(str(_shelf(n)) for n in needs))} if needs else {}


def python(*needs):
    """(a Python without a window that has these libraries, what its environment needs)."""
    own = Path(sys.executable)
    if not own.name.lower().startswith("python"):
        names = ("bin/python.exe", f"bin/python3.{sys.version_info[1]}", "bin/python3", "bin/python")
        own = next((p for p in (Path(sys.prefix) / n for n in names) if p.is_file()), own)
    missing = [n for n in needs if _shelf(n) is None]
    if missing and (place := folder_of("ONNX")) and (theirs := _own_python(place)):
        shelf = (place / "Lib/site-packages", *place.glob("lib/python3*/site-packages"))
        if all(any((p / n).is_dir() for p in shelf) for n in needs):
            return theirs, {}
    if missing or not own.name.lower().startswith("python") or not own.is_file():
        raise ValueError(
            f"这个 Blender 的 Python 里没有 {'、'.join(missing) or '可以单独跑的程序'}；"
            "请用户用 vision.use name=ONNX folder=… 指到一个装了 "
            f"{'、'.join(needs) or 'onnxruntime'} 的 Python 环境"
        )
    return own, _shelves(*needs)


def runner():
    """(a Python that can run ONNX models, what its environment needs). Whatever is there already is taken: a
    copy the user pointed to, the library in this Python, the one the picture tools of the studio fetched."""
    if place := folder_of("ONNX"):
        if own := _own_python(place):
            return own, {}
        return python()[0], {"PYTHONPATH": str(place)}
    if _shelf("onnxruntime"):
        return python("onnxruntime")
    if place := _studio():
        return python()[0], {"PYTHONPATH": str(place)}
    raise ValueError(
        "还没有跑 ONNX 的库：vision.fetch name=ONNX，"
        "或者请用户用 vision.use 指到装了 onnxruntime 的 Python 环境"
    )


def _studio():
    try:
        from ..infheart.src.studio.image_edit.local_ai import store as theirs

        spec, have = theirs.current_runtime(), theirs.LocalAIStore(theirs.default_root())
        return have.runtime_dir(spec) if spec and have.runtime_ready(spec) else None
    except Exception:  # the studio is optional
        return None


def start(program, args, *, feature, folder, env=None):
    """A script of ours or theirs in a process of its own, without a window. Whoever starts one ends it with
    `end`."""
    from ..blender import prefs

    policy = prefs.process_policy()
    return procenv.spawn(
        replace(policy, programs=policy.programs | {program}),
        [program, "-B", *map(str, args)],
        feature=feature,
        env_extra={"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", **(env or {})},
        cwd=folder,
    )


def end(job, seconds):
    """(exit code, what it said), once it is done. One that takes too long is stopped with all it started, and
    so is one that whoever asked no longer waits for."""
    try:
        text = job.communicate(timeout=seconds)[0].decode("utf-8", "replace")
    except Exception:
        raise ValueError(f"{seconds} 秒没跑完，停了") from None
    finally:
        procenv.stop(job)
    return job.returncode, text


def run(program, args, *, feature, folder, env=None, seconds=110):
    return end(start(program, args, feature=feature, folder=folder, env=env), seconds)


# ---------------------------------------------------------------- operations
def status():
    out = {}
    for name, tool in TOOLS.items():
        place = folder_of(name)
        out[name] = {
            "ready": place is not None,
            "folder": str(place or ""),
            "now": _NOW.get(name, ""),
            "does": tool.does,
            "by": tool.by,
            "licence": tool.licence,
            "page": tool.page,
            "megabytes": tool.megabytes,
        }
    return out


def _tools(context, values):
    out = status()
    text = "；".join(
        f"{n}：{'能用' if t['ready'] else t['now'] or '没装，用 vision.fetch 下载'}" for n, t in out.items()
    )
    return Result(True, text, {"tools": out})


def _use(context, values):
    name = values["name"]
    tool, place = TOOLS[name], Path(values["folder"]).expanduser().resolve()
    if not (place / tool.main).is_file() and not (name == "ONNX" and _own_python(place)):
        raise ValueError(
            f"{place} 里没有 {tool.main}" + ("，也不是一个 Python 环境" if name == "ONNX" else "")
        )
    _stamp(root() / name, {"folder": str(place)})
    return Result(True, f"{name} 用你自己的那份：{place}", {"tools": status()})


def _fetch(context, values):
    from ..blender import prefs

    name = values["name"]
    tool, home = TOOLS[name], root() / name
    own = _own_copy(name)
    if folder_of(name) and not (own and values.get("pinned")):
        more = f"，是你自己的那份：{own}；要换成登记的这份就加 pinned=true" if own else ""
        return Result(True, f"{name} 已经有了{more}", {"tools": status()})
    if not bpy.app.online_access:
        raise ValueError(
            "Blender 没开联网：编辑 > 偏好设置 > 系统 > 允许在线访问；已经有一份的用 vision.use 指过去"
        )
    if busy(name):
        return Result(True, _NOW[name], {"tools": status()})
    # Blender's switch was asked above, in its own thread
    policy = replace(prefs.egress_policy(), online_access=lambda: True)
    _NOW[name] = "正在下载"

    def work():
        try:
            unpack(download(policy, tool), tool, home)
            _NOW.pop(name, None)
        except Exception as error:  # told to whoever looks next
            _NOW[name] = f"没装上：{error}"

    worker = threading.Thread(target=work, name=f"mrelay-fetch-{name}", daemon=True)
    worker.start()
    if values.get("wait", True):
        worker.join(
            90
        )  # whoever asks over MCP gives up after 120; it goes on, and vision.tools tells how far it is
    said = _NOW.get(name, "")
    if said.startswith("没装上"):
        return Result(False, said, {"tools": status()})
    return Result(True, said or f"{name} 装好了，没有放进产品里：{folder_of(name)}", {"tools": status()})


REGISTRY.add(
    Operation(
        id="vision.tools",
        label="外部工具",
        description="没有放进产品的模型和库：哪些能用，哪些没装，谁做的、什么许可证。都在后台跑，不开窗口",
        run=_tools,
        undo=False,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="vision.fetch",
        label="下载外部工具",
        description="缺了才下载：固定版本，核对内容，放到用户自己的目录，不进产品。"
        "没下载完就再问 vision.tools",
        params=(
            Param("name", "enum", "哪个工具", choices=tuple(TOOLS), required=True),
            Param("wait", "bool", "等它下载，最多一分半", default=True),
            Param("pinned", "bool", "现在用的是你自己的那份时，换成登记的这份；你那份不删", default=False),
        ),
        run=_fetch,
        undo=False,
        effect="destructive",  # something from the net comes onto the computer: a person says yes first
    )
)
REGISTRY.add(
    Operation(
        id="vision.use",
        label="用已有的工具",
        description="模型或库你已经有一份：指到它在的文件夹，不下载。"
        "ONNX 也可以指到一个装了 onnxruntime 的 Python 环境",
        params=(
            Param("name", "enum", "哪个工具", choices=tuple(TOOLS), required=True),
            Param("folder", "str", "它在的文件夹", required=True),
        ),
        run=_use,
        undo=False,
        effect="destructive",
        agent=False,  # it says which program runs later: that is for a person to say, at every tier
    )
)
