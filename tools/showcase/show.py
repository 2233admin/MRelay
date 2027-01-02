# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""成果展示：近景扫光 → 一件件从大面长出来 → 转一圈（中间露一次布线）→ 和原画并排。

python show.py 配置.json [--step 20]   # 带 --step 只抽几帧拼成一张样图

配置：成品、输出、原画（和裁剪比例）、身（一直在的件）、衣（只要身体出现就必须穿着的件）、步。
每步写名字和件（按名字开头认），镜头按零件自己的位置和大小取，不用写坐标。
"""

import argparse
import glob
import itertools
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FPS, W, H, DONE = 24, 1920, 1080, 7.0


def ease(x):
    x = min(1, max(0, x))
    return x * x * (3 - 2 * x)


def starts(name, words):
    return any(name.startswith(w) for w in words)


def frame_for(parts, fill=0.62):
    """看这几件最清楚的镜头：角度朝着它们所在的那一侧，大小让它们占满画面六成。"""
    lo = [min(p["low"][i] for p in parts) for i in range(3)]
    hi = [max(p["high"][i] for p in parts) for i in range(3)]
    x, y = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    off = math.hypot(x, y)
    ang = math.degrees(math.atan2(x, -y)) if off > 0.25 * max(hi[0] - lo[0], hi[1] - lo[1]) else 0
    ang = max(-150, min(150, ang))
    a = math.radians(ang)
    scale = min(H * fill / (hi[2] - lo[2] + 1), W * 0.5 / (max(hi[0] - lo[0], hi[1] - lo[1]) + 1))
    return dict(
        Ang=ang,
        Cx=x * math.cos(a) + y * math.sin(a),
        Cy=(lo[2] + hi[2]) / 2 - 389,
        Scale=max(1.37, min(4.2, scale)),
    )


def growth(x):
    """一件从无到有：拉出大面 → 三次加线 → 刷色。返回（形状，刷色）。"""
    marks = [(0, 0), (0.34, 4), (0.42, 4.02), (0.54, 5), (0.66, 6), (0.76, DONE), (1, DONE)]
    for (a, u), (b, v) in itertools.pairwise(marks):
        if x <= b:
            return u + (v - u) * (x - a) / (b - a), ease((x - 0.74) / 0.26)
    return DONE, 1


def plan(cfg, parts):
    always, wear, steps = cfg["身"], cfg["衣"], cfg["步"]
    if not any(starts(p["name"], wear) for p in parts):
        sys.exit("配置里的“衣”一件也没对上：身体出现时必须穿着衣服，先把名字写对")
    owner = {}
    for p in parts:
        n = p["name"]
        if starts(n, always + wear):
            owner[n] = -1
            continue
        owner[n] = next((i for i, s in enumerate(steps) if starts(n, s["件"])), None)
        if owner[n] is None:
            sys.exit(f"{n} 没写在哪一步里")
    shots, whole = [], dict(Ang=0, Cx=0, Cy=-4, Scale=1.37)
    done = [[DONE, 1]] * len(parts)

    def add(cam, show, az, el=34, text="", lay="one"):
        shots.append(
            dict(
                cam,
                Ang=cam["Ang"] % 360,
                Tilt=-3.35,
                Az=az,
                El=el,
                W=W if lay == "one" else W // 2,
                H=H,
                Show=show,
                text=text,
                lay=lay,
            )
        )

    head = frame_for([p for p in parts if starts(p["name"], cfg["脸"])], 0.5)
    head.update(Ang=0, Cx=0)
    head.update(cfg.get("脸镜头", {}))
    for i in range(round(2.2 * FPS)):
        x = i / (2.2 * FPS)
        add(dict(head, Ang=-14 + 28 * ease(x)), done, -70 + 140 * ease(x))
    last = dict(head, Ang=14)
    for s, step in enumerate(steps):
        mine = [p for p in parts if owner[p["name"]] == s]
        order = [next(i for i, w in enumerate(step["件"]) if p["name"].startswith(w)) for p in mine]
        cam, n = dict(frame_for(mine), **step.get("镜头", {})), round(step.get("秒", 2) * FPS)
        late = step.get("错开", 0.25)
        for i in range(n):
            x = (i + 1) / n
            m = ease(x * 2.2)
            c = {k: last[k] + (cam[k] - last[k]) * m for k in cam}
            c["Ang"] += step.get("转", 14) * (ease(x) - 0.5) * m
            at = {p["name"]: late * o / max(1, max(order)) for p, o in zip(mine, order, strict=True)}
            show = []
            for p in parts:
                o = owner[p["name"]]
                if o < s:
                    show.append([DONE, 1])
                elif o > s:
                    show.append([-1, 0])
                else:
                    u = (x - at[p["name"]]) / (1 - late) / 0.94
                    show.append(list(growth(min(1, u))) if u > 0 else [-1, 0])
            add(c, show, -38 + 20 * math.sin(3 * x), text=step["名"])
        last = c
    for i in range(round(4.5 * FPS)):
        x = (i + 1) / (4.5 * FPS)
        m = ease(x * 4)
        c = {k: last[k] + (whole[k] - last[k]) * m for k in whole}
        c["Ang"] = last["Ang"] + (360 - last["Ang"]) * ease(x)
        bare = 1 - ease((x - 0.3) * 8) + ease((x - 0.62) * 6)
        add(c, [[DONE, min(1, bare)]] * len(parts), -38 + 60 * math.sin(math.pi * x))
    if cfg.get("原画"):
        for i in range(round(2.6 * FPS)):
            x = i / (2.6 * FPS)
            add(whole, done, -38 + 76 * ease(x), lay="two")
    return shots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cfg")
    ap.add_argument("--step", type=int, default=1)
    a = ap.parse_args()
    with open(a.cfg, encoding="utf8") as f:
        cfg = json.load(f)
    began, work = time.time(), os.path.abspath(cfg["输出"])
    os.makedirs(work, exist_ok=True)
    exe = os.path.join(work, "cine.exe" if os.name == "nt" else "cine")
    subprocess.run(["go", "build", "-o", exe, os.path.join(HERE, "cine.go")], check=True)
    mark = os.path.join(work, "names.json")
    if not os.path.exists(mark) or os.path.getmtime(mark) < max(
        os.path.getmtime(cfg["成品"]), os.path.getmtime(os.path.join(HERE, "grow.py"))
    ):
        subprocess.run(
            [
                *cfg.get("开工", []),
                cfg.get("python", sys.executable),
                "-X",
                "utf8",
                os.path.join(HERE, "grow.py"),
                cfg["成品"],
                work,
            ],
            check=True,
        )
    with open(mark, encoding="utf8") as f:
        parts = json.load(f)
    shots = plan(cfg, parts)[:: a.step]
    for f in glob.glob(os.path.join(work, "*_a.png")) + glob.glob(os.path.join(work, "f", "*.png")):
        os.remove(f)
    jobs = [
        {k: v for k, v in s.items() if k not in ("text", "lay")} | dict(Out=f"q{i:04}")
        for i, s in enumerate(shots)
    ]
    subprocess.run([exe], input=json.dumps(jobs).encode(), cwd=work, check=True)
    print(len(jobs), "帧拍完", round(time.time() - began), "秒", flush=True)
    font = ImageFont.truetype(cfg.get("字体", "C:/Windows/Fonts/segoeui.ttf"), 38)
    draw = None
    if cfg.get("原画"):
        draw = Image.open(cfg["原画"]).convert("RGB")
        x0, y0, x1, y1 = cfg.get("原画裁剪", [0, 0, 1, 1])
        draw = draw.crop(
            (round(x0 * draw.width), round(y0 * draw.height), round(x1 * draw.width), round(y1 * draw.height))
        )
        k = 1.37 * 778 / draw.height
        draw = draw.resize((round(draw.width * k), round(draw.height * k)), 1)
    os.makedirs(os.path.join(work, "f"), exist_ok=True)

    def put(z):
        i, s = z
        im = Image.open(os.path.join(work, f"q{i:04}_a.png")).convert("RGB")
        if s["lay"] == "two":
            o = Image.new("RGB", (W, H), draw.getpixel((3, 3)))
            o.paste(draw, (W // 4 - round(cfg.get("原画中线", 0.5) * draw.width), H // 2 - draw.height // 2))
            o.paste(im, (W // 2, 0))
            im = o
        g = ImageDraw.Draw(im)
        if s["lay"] == "two":
            g.text((W // 4, H - 26), "drawing", font=font, fill=(110, 100, 95), anchor="ms")
            g.text((W * 3 // 4, H - 26), "model", font=font, fill=(225, 220, 215), anchor="ms")
        elif s["text"]:
            g.text((48, H - 40), s["text"], font=font, fill=(225, 220, 215), anchor="ls")
        im.save(os.path.join(work, "f", f"{i:04}.png"), compress_level=1)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(put, enumerate(shots)))
    if a.step > 1:
        ims = [
            Image.open(f).resize((640, 360), 1) for f in sorted(glob.glob(os.path.join(work, "f", "*.png")))
        ]
        sheet = Image.new("RGB", (4 * 640, -(-len(ims) // 4) * 360))
        for i, im in enumerate(ims):
            sheet.paste(im, (i % 4 * 640, i // 4 * 360))
        sheet.save(os.path.join(work, "样图.png"))
    else:
        out = os.path.join(work, "展示.mp4")
        subprocess.run(
            [
                shutil.which("ffmpeg"),
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                os.path.join(work, "f", "%04d.png"),
                "-c:v",
                "libx264",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                out,
            ],
            check=True,
        )
    for f in glob.glob(os.path.join(work, "q*_a.png")):
        os.remove(f)
    print(f"{len(shots) / FPS:.1f} 秒的片子，用了 {time.time() - began:.0f} 秒")


if __name__ == "__main__":
    main()
