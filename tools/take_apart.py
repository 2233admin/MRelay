# SPDX-License-Identifier: GPL-3.0-only
"""Takes a drawn character apart into transparent layers with Codex's own picture tool, one layer a call:

    python tools/take_apart.py table.json FOLDER [NAME ...]

`table.json`: {"picture": "front.png", "parts": {"front hair": {"keep": "...", "hidden": "...", "drop":
"..."}}}, what lies in front first. `keep` says what the layer is, `hidden` what is to be painted in
where other things covered it, `drop` what is easily left in by mistake. Every layer keeps its place and
size, so `vision.layers` can lay it back over the drawing. A layer that comes without real transparency
is asked for once more.

Only layers that are not there yet are made; delete one to have it made again. Names after the folder:
only these.     python tools/take_apart.py --locks HAIR.png FOLDER

goes on with one layer of hair, as `vision.locks` cuts it out: a depth map of it (depth.png) and, painted from
both, one flat colour a lock (colours.png). `vision.locks` makes one answer of the three.

Uses the account Codex is signed in with.
"""

import concurrent.futures
import json
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

AT_ONCE = 6
DEPTH = """src.png is one layer of hair of an anime character, cut out. Paint the depth map of it: exactly the
same framing, size, outline and place as src.png, in pure grey values, the nearest point to the
viewer white, the farthest dark grey, linear in between, as a renderer would write it from the
finished 3D model.
Every lock of hair is a solid, rounded, tapering tuft: nearest along its middle, falling away to
both edges. Where one lock lies over another there is a clean sharp step along the drawn line, the
upper lock clearly lighter than the one below it. Where a line only decorates the inside of one lock
there is no step. Follow the drawn lines of src.png exactly; do not straighten, move or tidy them.
No outlines, no shading by light, no colour, no texture. The background is pure black."""
COLOURS = """src.png is one layer of hair of an anime character, cut out; depth.png is its depth map, lighter
is nearer. Paint a colour-coded lock map of src.png: exactly the same framing, outline, size and place,
every single lock filled with one flat, plain colour of its own, with hard edges.
A lock is one tapering piece of hair from its root to its own pointed tip. Read both pictures: where
the depth steps along a drawn line, one lock ends and another begins; where neither a line is drawn
nor the depth steps there is no border, never cut there. The drawn lines of src.png say exactly
where a border runs; do not straighten, move or tidy them. Where a lock passes over another one it
hides it, so the lower one shows on both sides in its same colour. Thin loose strands get a colour
of their own too. Lines that only decorate the inside of a lock do not split it.
Neighbouring locks get strongly different colours. No shading, no gradients, no outlines, no
highlights, no texture. White background."""
RULES = (
    "Edit src.png and keep only one part of it, cut out like a layer for a Live2D rig. Everything "
    "kept stays exactly where it is, at the same size, with the same lines and colours; the canvas is "
    "not cropped or moved. Everything else is removed and genuinely transparent, with a real alpha "
    "channel (no checkerboard painted in, no white, no halo). This is a cut-out, not a new drawing: "
    "every line of the part that can be seen in src.png lies exactly where src.png has it, curl for "
    "curl and fold for fold; nothing is simplified, tidied, made symmetric or given another pose."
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
    for attempt in (1, 2):
        ask = f"{TOOL}\n{request(part)}"
        if attempt == 2:
            ask += " The last attempt had no transparency at all: the alpha channel must be real."
        said = painted(place, ask, ["src.png"], out.name)
        if out.exists() and see_through(out):
            return name, f"done, attempt {attempt}"
        if out.exists():
            out.replace(place / f"opaque-{attempt}.png")
    return name, f"FAILED: {said}"


def painted(place, ask, shown, out):
    """Has one picture made from those shown; returns what went wrong, if anything did."""
    codex = shutil.which("codex")
    if not codex:
        return "codex is not installed"
    note = Path(out).stem
    (place / f"{note}-ask.txt").write_text(ask, encoding="utf-8")
    command = [codex, "exec", "--skip-git-repo-check", "--sandbox", "workspace-write", "-C", str(place)]
    for q in shown:
        command += ["-i", str(place / q)]
    try:
        done = subprocess.run(
            [*command, "-"],
            input=ask,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
    except subprocess.TimeoutExpired:
        return "no answer in ten minutes"
    log = place / f"{note}-log.txt"
    log.write_text(done.stdout + done.stderr, encoding="utf-8")
    return "" if (place / out).exists() else f"see {log}"


def locks(layer, folder):
    """The three pictures `vision.locks` reads, from one layer of hair."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(layer, folder / "src.png")
    how = TOOL.replace("a transparent background, ", "").replace(
        "preserve the generated alpha channel, and", "and"
    )
    for out, ask, shown in (
        ("depth.png", DEPTH, ["src.png"]),
        ("colours.png", COLOURS, ["src.png", "depth.png"]),
    ):
        if not (folder / out).exists():
            words = how.replace("out.png", out).replace("picture src.png", " and ".join(shown))
            for _ in range(2):  # the service now and then turns down or loses what it does the next time
                wrong = painted(folder, f"{words}\n{ask}", shown, out)
                if not wrong:
                    break
            else:
                return f"FAILED {out}: {wrong}"
    return "done"


def main():
    if sys.argv[1] == "--locks":
        said = locks(Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve())
        print(sys.argv[3], said)
        return int(said != "done")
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
    return int(any(what.startswith("FAILED") for _, what in said))


if __name__ == "__main__":
    sys.exit(main())
