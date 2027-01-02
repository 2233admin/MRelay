# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""每做出一版，走一次同样的门：全部检查跑一遍，出同一套检查片，和上一版比，记进账本。

python gate.py 验收.json [这一版改了什么]    有一样不过就退出码 1
python gate.py is 验收.json                  现在这个文件是不是验收合格的那一版

验收.json：
{"model": "绑.blend", "folder": "验收",
 "checks": {"身体": {"run": "tools/rig/bare.py {model} 素体", "on": ["素体"]},
            "绑定": {"run": "tools/rig/check.py {model}"}}}

`on` 写这条检查看哪些零件（名字里有这几个字），不写就是全部。那些零件没变、上次又是合格的，就沿用上次的结果；
变了一件，看着它的检查全部重来。只用 Python 标准库，检查各自开进程，同时最多两个。
"""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SHEET = os.path.join(HERE, "sheet.py")
STUCK = 3  # the same fault in this many versions running: more of the same will not do it
SPOT = re.compile(r"\((-?\d+\.\d+)、(-?\d+\.\d+)、(-?\d+\.\d+)\)")  # 毛病在哪，米


def sign(path):
    h = hashlib.sha256()
    with open(path, "rb") as file:
        while piece := file.read(1 << 20):
            h.update(piece)
    return h.hexdigest()[:16]


def run(words, patience=600):
    """(过没过, 说了什么)。每条检查用退出码说话，@ 开头的行是给人看的。"""
    said = subprocess.run(
        [sys.executable, "-X", "utf8", *words],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=patience,
    )
    text = said.stdout.decode("utf8", "replace").splitlines()
    told = [line[2:] for line in text if line.startswith("@ ")]
    if said.returncode and not told:
        told = [line for line in text if line.strip()][-3:]
    return said.returncode == 0, told


def watched(check, prints):
    """这条检查看着的零件的手印。"""
    on = check.get("on")
    return {k: v for k, v in prints.items() if not on or any(word in k for word in on)}


def reusable(check, prints, before):
    """上次合格，命令没改，看着的零件一件没变，才沿用。"""
    return bool(
        before and before["ok"] and before["run"] == check["run"] and before["saw"] == watched(check, prints)
    )


def faults(lines):
    """一条毛病去掉里面的数，留下是哪一种，好认出同一条毛病又来了。"""
    return {re.sub(r"[-+]?\d+(\.\d+)?%?", "#", line) for line in lines}


def kinds(lines, parts):
    """{哪一种毛病: [哪几件有]}，去掉零件名、数和位置再比。"""
    names, out = sorted(parts, key=len, reverse=True), {}
    for line in lines:
        on = next((n for n in names if n in line), None)
        if on:
            kind = faults([SPOT.sub("", line.replace(on, "某件"))]).pop()
            out.setdefault(kind, []).append(on)
    return out


def spread(lines, parts):
    """同一种毛病在几件上都有的。一处查出来，同类的地方一起修，别修一处漏一处。"""
    return {k: v for k, v in kinds(lines, parts).items() if len(v) > 1}


def halfway(now, before, parts):
    """上一版好几件有的毛病，这一版只修好了其中几件：[还剩的]。"""
    still, out = kinds(now, parts), []
    for kind, on in spread(before, parts).items():
        left = [n for n in on if n in still.get(kind, ())]
        if 0 < len(left) < len(on):
            out.append(left)
    return out


def compared(now, history):
    """和以前的版本比：(新坏的, 修好的, 连着几版都没过的)。"""
    last = history[-1]["checks"] if history else {}
    worse = [k for k, c in now.items() if not c["ok"] and last.get(k, {"ok": False})["ok"]]
    better = [k for k, c in now.items() if c["ok"] and not last.get(k, {"ok": True})["ok"]]
    stuck = {}
    for name, c in now.items():
        if c["ok"] or len(history) < STUCK - 1:
            continue
        same = faults(c["said"])
        for old in history[-(STUCK - 1) :]:
            was = old["checks"].get(name, {"ok": True, "said": []})
            same &= set() if was["ok"] else faults(was["said"])
        if same:
            stuck[name] = sorted(same)
    return worse, better, stuck


def read(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf8") as file:
        return [json.loads(line) for line in file if line.strip()]


def plan_of(path):
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    home = os.path.dirname(os.path.abspath(path))
    for key in ("model", "folder"):
        plan[key] = os.path.join(home, plan[key])
    return plan


def gate(plan, note=""):
    os.makedirs(plan["folder"], exist_ok=True)
    book = os.path.join(plan["folder"], "账本.jsonl")
    history, began = read(book), time.time()
    sha = sign(plan["model"])
    marks = os.path.join(plan["folder"], "手印.json")
    ok, told = run([SHEET, "prints", plan["model"], marks])
    if not ok:
        raise SystemExit("@ 打不开这个文件：" + " ".join(told))
    with open(marks, encoding="utf8") as file:
        prints = json.load(file)
    last = history[-1]["checks"] if history else {}
    done, todo = {}, {}
    for name, check in plan["checks"].items():
        if reusable(check, prints, last.get(name)):
            done[name] = {**last[name], "kept": True}
        else:
            todo[name] = check
    shots = os.path.join(plan["folder"], f"版{len(history) + 1:03}")
    with ThreadPoolExecutor(2) as pool:
        film = pool.submit(run, [SHEET, "shoot", plan["model"], shots])
        asked = {
            name: pool.submit(run, [w.format(**plan) for w in shlex.split(check["run"])])
            for name, check in todo.items()
        }
        for name, answer in asked.items():
            ok, told = answer.result()
            done[name] = {
                "ok": ok,
                "said": told,
                "run": todo[name]["run"],
                "saw": watched(todo[name], prints),
            }
        shot, told = film.result()
    faulty = [line for c in done.values() if not c["ok"] for line in c["said"]]
    if SPOT.search("".join(faulty)):  # circle them, so nobody has to hunt for them
        where = os.path.join(shots, "毛病.json")
        with open(where, "w", encoding="utf8") as file:
            json.dump(faulty, file, ensure_ascii=False)
        ringed = run([SHEET, "ring", plan["model"], where])[1]
    else:
        ringed = []
    done["检查片"] = {"ok": shot, "said": told, "run": "", "saw": {}}
    worse, better, stuck = compared(done, history)
    good = all(c["ok"] for c in done.values())
    row = {
        "版": len(history) + 1,
        "时间": time.strftime("%Y-%m-%d %H:%M"),
        "文件": sha,
        "改了": note,
        "合格": good,
    }
    with open(book, "a", encoding="utf8", newline="\n") as file:
        file.write(json.dumps({**row, "checks": done}, ensure_ascii=False) + "\n")

    for name, c in done.items():
        print(f"@ {'过' if c['ok'] else '没过'} {name}{'（零件没变，沿用上次）' if c.get('kept') else ''}")
        if not c["ok"]:
            for line in c["said"]:
                print("@     " + line)
    for line in ringed:
        print("@ " + line)
    for name, c in done.items():
        if not c["ok"]:
            for kind, on in spread(c["said"], prints).items():
                print(f"@ 同一种毛病有 {len(on)} 件，一起修：{'、'.join(on)}（{kind}）")
            was = last.get(name, {"said": []})["said"]
            for left in halfway(c["said"], was, prints):
                print(f"@ 上一版的毛病只修了一半，还剩：{'、'.join(left)}")
    if worse:
        print("@ 这一版新坏的：" + "、".join(worse))
    if better:
        print("@ 这一版修好的：" + "、".join(better))
    for name, same in stuck.items():
        print(f"@ {name} 连着 {STUCK} 版是同一条毛病：{'；'.join(same)}")
        print("@     别再照老办法调，先给工具补一个量法，或者一个能单独调的数")
    print(f"@ 第 {row['版']} 版{'合格' if good else '不合格'}，{time.time() - began:.0f} 秒")
    print(f"@ 检查片在 {shots}，合格了也要看图")
    return good


def main(words):
    if words[0] == "is":
        plan = plan_of(words[1])
        rows = read(os.path.join(plan["folder"], "账本.jsonl"))
        good = [r for r in rows if r["合格"] and r["文件"] == sign(plan["model"])]
        print(f"@ 是第 {good[-1]['版']} 版，合格" if good else "@ 这个文件没有验收合格过")
        return bool(good)
    return gate(plan_of(words[0]), " ".join(words[1:]))


if __name__ == "__main__":
    sys.exit(not main(sys.argv[1:]))
