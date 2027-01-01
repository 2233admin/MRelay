# SPDX-License-Identifier: GPL-3.0-only
"""standin.py HOW ANSWER, and MRELAY_BLENDER: takes the place of an agent, to try the whole way without a model.

HOW: perfect, nothing, half (half of the fault is mended), damage (the fault is mended, another is made elsewhere),
rebuilt (a smooth head put together anew), spoilt (was perfect, then went on), moved, fail (hands in nothing)."""

import json
import os
import sys
import time
from pathlib import Path

import cases
import numpy as np

OTHER = {"brow": "mouth", "eyes": "mouth", "ear": "mouth", "hollow": "mouth", "mouth": "brow", "ring": "brow"}


def made(how, points, faces, marks, fault, seed, size=1.0):
    """(points, faces) of what is handed in."""
    bad, wrong = cases.faulty(points, faces, marks, fault, seed, size)[:2] if fault else (points, faces)
    if how == "nothing":
        return bad, wrong
    if how == "perfect":
        return points, faces
    if how == "half":
        return (points + bad) / 2, wrong
    if how == "damage":
        return cases.faulty(points, faces, marks, OTHER.get(fault, "brow"), seed + 1, size)[:2]
    if how == "moved":
        return points + [0.01, 0, 0], faces
    if how == "rebuilt":
        return rebuilt(points, faces), faces
    raise SystemExit("handed in nothing")


def rebuilt(points, faces, rounds=6):
    """Every point goes where its neighbours are, again and again: the same head, as if modelled by another hand."""
    pairs = np.array([(a, b) for f in faces for a, b in zip(f, (*f[1:], f[0]))])
    pairs = np.unique(np.sort(pairs, 1), axis=0)
    pairs = np.concatenate([pairs, pairs[:, ::-1]])
    many = np.bincount(pairs[:, 0], minlength=len(points))[:, None]
    for _ in range(rounds):
        total = np.column_stack([np.bincount(pairs[:, 0], points[pairs[:, 1], i], len(points)) for i in range(3)])
        points = np.where(many > 0, total / np.maximum(many, 1), points)
    return points


if __name__ == "__main__":
    how, told, blender = sys.argv[1], json.loads(sys.argv[2]), json.loads(os.environ["MRELAY_BLENDER"])
    print(json.dumps({"type": "item.completed", "item": {"type": "command_execution", "command": "ls drawings"}}))
    answer = cases.answer(told["case"], Path(told["vault"]) / "answers", blender)
    _, fault, seed = cases.split(told["case"])
    if how == "spoilt":  # a better version on the way
        cases.saved("handin.npz", *made("perfect", *answer, fault, seed, told["size"]))
        cases.blend(blender, "write", "handin.npz", "better.blend")
        time.sleep(7)
        how = "damage"
    cases.saved("handin.npz", *made(how, *answer, fault, seed, told["size"]))
    cases.blend(blender, "write", "handin.npz", "head.blend")
    use = {"input_tokens": 1000, "cached_input_tokens": 400, "output_tokens": 50}
    print(json.dumps({"type": "turn.completed", "usage": use}))
