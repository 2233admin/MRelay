# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Starts a coding agent on a folder, once the folder is known to work inside the agent's own sandbox.

    python worker.py run FOLDER --needs out.blend,notes.md --try "bash look.sh" [--image a.png]
    python worker.py how FOLDER        what it is doing, and which of its commands failed
    python worker.py check FOLDER      only the trial, no agent
    python worker.py tools FOLDER      copies the tools there and says where

What used to stop runs, and what is done about it here, once for all of them:
- a venv's python.exe starts a second python from a place the sandbox may not open. A python that the sandbox
  can start is looked for and put first on PATH, with the venv's packages, so `python x.py` has bpy
- a refused command asked a person who is not there. Nobody is asked: it fails at once and the agent goes on
- the usual temp folder lies outside what may be written. The folder gets its own
- two agents and a test each start a Blender and the computer runs out of memory. Whoever imports bpy waits
  for one of two seats (see seats/sitecustomize.py), which the system takes back when the process ends
- the tools were mended while a run was using them: an old program read new data and took all the memory.
  A run has its own copy of the tools, as they were when it began, in .repo (MRELAY_REPO in its commands)
The agent stays in its sandbox: it writes in its folder and nowhere else."""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEATS = Path(os.environ.get("MRELAY_SEATS") or Path(os.environ.get("TMP", "/tmp")) / "blender-seats")
MODEL = os.environ.get("MRELAY_WORKER_MODEL", "")
PROVIDER = os.environ.get("MRELAY_WORKER_PROVIDER", "")
WHY = (
    (
        "沙盒不让",
        r"Access is denied|Permission denied|拒绝访问|PermissionError|Unable to create process|rejected",
    ),
    ("少装了东西", r"ModuleNotFoundError|No module named|command not found|not recognized"),
    ("内存不够", r"MemoryError|out of memory"),
    ("路径不对", r"No such file|FileNotFound"),
    ("它自己写错", r"Traceback|SyntaxError|Error:"),
)


def bash():
    """Git's bash on Windows: the one in system32 is another computer."""
    git = shutil.which("git")
    for up in Path(git).resolve().parents if git else ():
        if (up / "bin" / "bash.exe").exists():
            return str(up / "bin" / "bash.exe")
    return shutil.which("bash") or "bash"


def pythons(venv):
    """Pythons of the venv's version that are no venv themselves, and may therefore start inside a sandbox."""
    cfg = dict(re.findall(r"^(\S+)\s*=\s*(.+?)\s*$", (venv / "pyvenv.cfg").read_text("utf8"), re.M))
    version = ".".join((cfg.get("version_info") or cfg.get("version") or "3.13").split(".")[:2])
    exe = "python.exe" if os.name == "nt" else f"bin/python{version}"
    found = [Path(cfg["home"]) / Path(exe).name] if "home" in cfg else []
    uv = shutil.which("uv")
    if uv:
        root = subprocess.run(
            [uv, "python", "dir"], capture_output=True, text=True, encoding="utf8"
        ).stdout.strip()
        found += sorted(Path(root).glob(f"cpython-{version}*/{exe}")) if root else []
    return [p for p in dict.fromkeys(found) if p.exists()]


def packages(venv):
    return next(iter([*venv.glob("Lib/site-packages"), *venv.glob("lib/python*/site-packages")]))


def frozen(folder, repo=HERE.parents[1]):
    """The folder's own copy of the tools. A run that goes on goes on with the copy it began with."""
    own = folder / ".repo"
    if not own.exists():
        for part in ("tools", "src/mrelay"):
            shutil.copytree(
                repo / part,
                own / part,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".camera", "infheart", "wheels", "bin", "native"
                ),
            )
    return own


def settings(folder, python, venv, seats=SEATS):
    """The environment and the limits of one run, as options of codex. The trial and the agent get the
    same ones."""
    own = folder / ".tmp"
    env = {
        "PATH": os.pathsep.join([str(python.parent), str(Path(bash()).parent), os.environ["PATH"]]),
        "PYTHONPATH": os.pathsep.join([str(HERE / "seats"), str(packages(venv))]),
        "PYTHONUTF8": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MRELAY_SEATS": str(seats),
        "MRELAY_REPO": (folder / ".repo").as_posix(),
        **dict.fromkeys(("TEMP", "TMP", "TMPDIR"), str(own)),
    }
    table = "{" + ", ".join(f"{k} = {json.dumps(v, ensure_ascii=False)}" for k, v in env.items()) + "}"
    return env, [
        *("-c", 'sandbox_mode="workspace-write"'),
        *("-c", 'approval_policy="never"'),
        *("-c", f"sandbox_workspace_write.writable_roots={json.dumps([str(seats)], ensure_ascii=False)}"),
        *("-c", f"shell_environment_policy.set={table}"),
    ]


def inside(folder, env, options, line, seconds=100):
    """Runs a line of bash the way the agent's own commands run. Returns (worked, the end of what it said)."""
    codex = shutil.which("codex")
    try:
        r = subprocess.run(
            [codex, "sandbox", *options, bash(), "-c", line],
            cwd=folder,
            env={**os.environ, **env},
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=seconds,
        )
    except subprocess.TimeoutExpired:
        return False, f"{seconds} 秒没跑完"
    return r.returncode == 0, (r.stdout + r.stderr).decode("utf8", "replace").strip()[-600:]


def ready(folder, venv, tries):
    """Looks for a python that works in there and runs every trial line. Returns (env, options) or stops."""
    (folder / ".tmp").mkdir(exist_ok=True)
    SEATS.mkdir(parents=True, exist_ok=True)
    frozen(folder)
    said = ""
    for python in pythons(venv):
        env, options = settings(folder, python, venv)
        probe = 'python -c "import bpy, numpy, PIL" && touch .tmp/a && rm .tmp/a'
        ok, said = inside(folder, env, options, probe)
        if ok:
            break
    else:
        sys.exit(f"没开工：沙盒里没有一个能用的 Python。最后一次说：\n{said}")
    for line in tries:
        ok, said = inside(folder, env, options, line)
        if not ok:
            sys.exit(f"没开工：这条命令在沙盒里跑不了：{line}\n{said}")
    print(f"自检过了：{python}，试了 {len(tries)} 条命令", flush=True)
    return env, options


def missing(folder, needs, started):
    """Results that are not there, or were there before the run and have not been touched."""
    return [n for n in needs if not (folder / n).exists() or (folder / n).stat().st_mtime < started]


def refused(folder, env, options, checks):
    """What the checks on the finished work say, each run the way the agent can run it itself."""
    out = []
    for line in checks:
        ok, said = inside(folder, env, options, line)
        if not ok:
            out.append(f"这条检查要过：{line}，它说：{said}")
    return out


def run(folder, a):
    env, options = ready(folder, a.venv, a.tries)
    done, log = folder / "好了.ok", folder / "1.jsonl"
    done.unlink(missing_ok=True)
    started, until, ask = time.time(), time.time() + a.minutes * 60, f"读 {a.task}，照它做完。没有人可以问。"
    for turn in range(a.again + 1):
        if log.exists():
            log.replace(folder / f"旧_{int(log.stat().st_mtime)}.jsonl")
        command = [shutil.which("codex"), "exec", "--json", "--skip-git-repo-check", *options]
        command += [*("-c", f"model_provider={a.provider}")] if a.provider else []
        command += ["-m", a.model] if a.model else []
        command += ["-c", f"model_reasoning_effort={a.effort}"]
        command += [x for image in a.images for x in ("-i", image)]
        with log.open("wb") as out, (folder / "1.err").open("wb") as err:
            try:
                code = subprocess.run(
                    [*command, "-o", "last.md", "-"],
                    cwd=folder,
                    env={**os.environ, **env},
                    input=ask.encode(),
                    stdout=out,
                    stderr=err,
                    timeout=max(1, until - time.time()),
                ).returncode
            except subprocess.TimeoutExpired:
                sys.exit(f"{a.minutes} 分钟到了还没做完，做到哪看 {log}")
        lacks = missing(folder, a.needs, started) or refused(folder, env, options, a.then)
        if code == 0 and not lacks:
            done.touch()
            print("跑成了")
            return
        print(f"第 {turn + 1} 次没成：退出码 {code}，还缺 {lacks}", flush=True)
        ask = (
            f"读 {a.task}。上一次做到一半断了，已经做的都在这个文件夹里，先看清楚，接着做完，"
            f"不要从头来。还缺：{'、'.join(lacks)}。没有人可以问。"
        )
    sys.exit(2)


def how(folder):
    """What the agent last said, how long ago, and its failed commands by reason."""
    log, said, ran, failed, last = folder / "1.jsonl", "", 0, collections.Counter(), {}
    for line in log.read_text("utf8", "replace").splitlines():
        try:
            item = json.loads(line).get("item", {})
        except ValueError:
            continue
        said = item.get("text") or said
        if item.get("exit_code") is None:
            continue
        ran += 1
        if item["exit_code"]:
            out = item.get("aggregated_output") or ""
            why = next((name for name, rule in WHY if re.search(rule, out, re.I)), "别的")
            failed[why] += 1
            last[why] = str(item.get("command", ""))[-120:]
    quiet = int(time.time() - log.stat().st_mtime)
    print(f"{'做完了' if (folder / '好了.ok').exists() else '在做'}，{quiet} 秒前有动静，跑了 {ran} 条命令")
    for why, n in failed.most_common():
        print(f"  {why} {n} 条，最近一条：{last[why]}")
    print(said[:600])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("run", "check", "how", "tools"))
    p.add_argument("folder", type=Path)
    p.add_argument("--venv", type=Path, default=os.environ.get("MRELAY_VENV"), help="有 bpy 的环境")
    p.add_argument("--task", default="任务.txt")
    p.add_argument("--image", dest="images", action="append", default=[])
    p.add_argument("--try", dest="tries", action="append", default=[], help="开工前在沙盒里试一遍的命令")
    p.add_argument("--needs", type=lambda s: s.split(","), default=[], help="做完必须交的文件")
    p.add_argument("--then", action="append", default=[], help="交的东西要过的检查；没过就带着它说的话接着做")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--provider", default=PROVIDER)
    p.add_argument("--effort", default="high")
    p.add_argument("--minutes", type=float, default=90)
    p.add_argument("--again", type=int, default=1, help="断了以后接着做几次")
    a = p.parse_args()
    folder = a.folder.resolve()
    if a.what == "how":
        return how(folder)
    if a.what == "tools":
        return print(frozen(folder).as_posix())
    if not a.venv:
        p.error("要用 --venv 或 MRELAY_VENV 说明有 bpy 的环境在哪")
    if a.what == "check":
        ready(folder, a.venv, a.tries)
    else:
        run(folder, a)


if __name__ == "__main__":
    main()
