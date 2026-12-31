# SPDX-License-Identifier: GPL-3.0-only
"""Takes a drawn character apart into transparent layers with Codex's own picture tool, one layer a call:

    python tools/take_apart.py table.json FOLDER [NAME ...]

`table.json`: {"picture": "front.png", "parts": {"front hair": {"keep": "...", "hidden": "...", "drop":
"..."}}}, what lies in front first. `keep` says what the layer is, `hidden` what is to be painted in
where other things covered it, `drop` what is easily left in by mistake. Every layer keeps its place and
size, so `vision.layers` can lay it back over the drawing. A layer that comes without real transparency
is asked for once more.

Only layers that are not there yet are made; delete one to have it made again. Names after the folder:
only these. Uses the account Codex is signed in with.
"""

import concurrent.futures
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

AT_ONCE = 4
RULES = (
    "Edit src.png and keep only one part of it, cut out like a layer for a Live2D rig. Everything "
    "kept stays exactly where it is, at the same size, with the same lines and colours; the canvas is "
    "not cropped or moved. Everything else is removed and genuinely transparent, with a real alpha "
    "channel (no checkerboard painted in, no white, no halo)."
)
TOOL = (
    "Use your built-in image generation tool exactly once with the attached picture src.png as the "
    "reference. Ask for a transparent background, the same shape as src.png and the largest size that "
    "fits, preserve the generated alpha channel, and save the result unchanged as out.png in the "
    "current folder. Do nothing else: no scripts that draw, no edits afterwards. The request for the "
    "picture:"
)


def request(part):
    """The words for one layer."""
    said = [RULES, f"Keep only {part['keep']}"]
    if part.get("hidden"):
        said.append(f"Where other things covered it, paint in {part['hidden']}")
    if part.get("drop"):
        said.append(f"Remove {part['drop']}")
    return " ".join(q.rstrip(".") + "." for q in said)


def alphas(path):
    """The alpha channel of a PNG row by row; nothing where it has none."""
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return
    wide, tall, bits, kind = struct.unpack(">IIBB", raw[16:26])
    if kind != 6 or bits != 8 or raw[28]:
        return
    data, at = b"", 8
    while at < len(raw):
        size = struct.unpack(">I", raw[at : at + 4])[0]
        if raw[at + 4 : at + 8] == b"IDAT":
            data += raw[at + 8 : at + 8 + size]
        at += size + 12
    rows, step = zlib.decompress(data), wide * 4 + 1
    above = [0] * wide
    for y in range(tall):  # alpha alone; every filter works byte by byte on its own channel
        how, line, left, corner = rows[y * step], rows[y * step + 4 : (y + 1) * step : 4], 0, 0
        for x in range(wide):
            up = above[x]
            if how == 0:
                guess = 0
            elif how == 1:
                guess = left
            elif how == 2:
                guess = up
            elif how == 3:
                guess = (left + up) // 2
            else:
                p = left + up - corner
                a, b, c = abs(p - left), abs(p - up), abs(p - corner)
                guess = left if a <= b and a <= c else up if b <= c else corner
            left = (line[x] + guess) & 255
            corner, above[x] = up, left
        yield list(above)


def see_through(path):
    """Whether a picture is empty in one place and full in another."""
    low, high = 255, 0
    for row in alphas(path):
        low, high = min(low, min(row)), max(high, max(row))
        if low < 40 and high > 230:
            return True
    return False


def make(name, part, picture, folder):
    place = folder / name
    out = place / "out.png"
    if out.exists():
        return name, "already there"
    place.mkdir(parents=True, exist_ok=True)
    shutil.copy2(picture, place / "src.png")
    codex = shutil.which("codex")
    if not codex:
        return name, "codex is not installed"
    for attempt in (1, 2):
        ask = f"{TOOL}\n{request(part)}"
        if attempt == 2:
            ask += " The last attempt had no transparency at all: the alpha channel must be real."
        (place / "ask.txt").write_text(ask, encoding="utf-8")
        try:
            done = subprocess.run(
                [
                    codex,
                    "exec",
                    "--skip-git-repo-check",
                    "--sandbox",
                    "workspace-write",
                    "-C",
                    str(place),
                    "-i",
                    str(place / "src.png"),
                    "-",
                ],
                input=ask,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=600,
            )
        except subprocess.TimeoutExpired:
            continue
        (place / "log.txt").write_text(done.stdout + done.stderr, encoding="utf-8")
        if out.exists() and see_through(out):
            return name, f"done, attempt {attempt}"
        if out.exists():
            out.replace(place / f"opaque-{attempt}.png")
    return name, f"FAILED, see {place / 'log.txt'}"


def main():
    table = Path(sys.argv[1]).resolve()
    told, folder = json.loads(table.read_text(encoding="utf-8")), Path(sys.argv[2]).resolve()
    only = set(sys.argv[3:]) or set(told["parts"])
    if odd := only - set(told["parts"]):
        sys.exit(f"not in the table: {', '.join(sorted(odd))}")
    picture = table.parent / told["picture"]
    with concurrent.futures.ThreadPoolExecutor(AT_ONCE) as pool:
        jobs = [pool.submit(make, n, q, picture, folder) for n, q in told["parts"].items() if n in only]
        said = [job.result() for job in jobs]
    for name, what in said:
        print(name, what)
    print("layers:", json.dumps({n: str(folder / n / "out.png") for n in told["parts"]}, ensure_ascii=False))
    return int(any(what.startswith(("FAILED", "codex")) for _, what in said))


if __name__ == "__main__":
    sys.exit(main())
