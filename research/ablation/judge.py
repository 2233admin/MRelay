# SPDX-License-Identifier: GPL-3.0-only
"""Which of two heads is nearer to the drawing, asked of somebody who looks: a person, or a model behind a command.

Every pair is asked twice, the second time the other way round. It is right only if both answers name the head that is
really nearer; who always takes the first one gets nothing. The way of asking is from BlenderFaceBench (arXiv
2611.36353). A judge is any function judge(drawing, one, two) of three pictures that returns 1 or 2. None is called
here by itself: judge.py VAULT RUN RUN OUT only makes the pictures of a pair."""

import json
import subprocess
import sys
from pathlib import Path

import cases
import numpy as np
from mrelay.vision import photo


def asked(judge, drawing, one, two):
    """(the picture that was chosen or None if the two answers differ, the answers as given)."""
    said = judge(drawing, one, two), judge(drawing, two, one)
    if not set(said) <= {1, 2}:
        raise ValueError(f"a judge says 1 or 2, not {said}")
    first, second = (one, two)[said[0] - 1], (two, one)[said[1] - 1]
    return (first if first == second else None), said


def counted(judge, pairs):
    """{pairs, right, wrong, torn: the answers depend on the order, share: right of all}. `pairs`: [(drawing, the
    picture of the nearer head, the picture of the other)]. The nearer one is asked first in every second pair only,
    so that the log shows nothing of it."""
    out = {"pairs": len(pairs), "right": 0, "wrong": 0, "torn": 0}
    for n, (drawing, near, far) in enumerate(pairs):
        chosen = asked(judge, drawing, *((near, far) if n % 2 else (far, near)))[0]
        out["torn" if chosen is None else "right" if chosen == near else "wrong"] += 1
    return out | {"share": out["right"] / len(pairs) if pairs else None}


def by_command(command):
    """A judge behind a program: {drawing}, {one}, {two} in its arguments become the pictures, its last word is 1 or 2."""

    def judge(drawing, one, two):
        words = {"drawing": drawing, "one": one, "two": two}
        call = [str(words[q[1:-1]]) if q[1:-1] in words and q[0] == "{" else q for q in command]
        done = subprocess.run(call, capture_output=True, text=True, timeout=600, check=True)
        return int(done.stdout.split()[-1])

    return judge


def sheet(points, faces, marks, frame, path):
    """A head in clay from the sides of the drawings, in a row, at the scale of the drawings."""
    parts, row = np.full(len(faces), "face", object), []
    for yaw in cases.VIEWS.values():
        picture, _, line, _ = cases.drawn(points, faces, parts, marks, yaw, frame)
        row.append(cases.inked(picture.mean(-1, keepdims=True).repeat(3, 2), line)[::2, ::2])
    path.write_bytes(photo.encode_png(np.concatenate(row, 1), color=True))


def pair(vault, runs, folder):
    """The pictures of two runs of the same case: (drawing, one, two), named so that they say nothing."""
    rows = [json.loads(q) for q in (vault / "ledger.jsonl").read_text("utf-8").splitlines()]
    told = [next(r for r in rows if r["run"] == run) for run in runs]
    if told[0]["case"] != told[1]["case"]:
        raise ValueError("two heads can only be compared if they are of the same case")
    points, _, marks = cases.answer(told[0]["case"], vault / "answers", [])
    drawn = vault / "drawn" / told[0]["case"][0] / "drawings"
    folder.mkdir(parents=True, exist_ok=True)
    row = np.concatenate([photo.on_paper(photo.load(drawn / f"{v}.png"))[::2, ::2] for v in cases.VIEWS], 1)
    (folder / "drawing.png").write_bytes(photo.encode_png(row, color=True))
    for name, run in zip(("one", "two"), runs, strict=True):
        sheet(*cases.mesh(vault / "made" / f"{run}.npz"), marks, cases.framed(points), folder / f"{name}.png")
    return tuple(folder / f"{q}.png" for q in ("drawing", "one", "two"))


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    print(*pair(Path(sys.argv[1]).resolve(), sys.argv[2:4], Path(sys.argv[4]).resolve()), sep="\n")
