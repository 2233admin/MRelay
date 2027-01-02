# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""What was done to a figure between its moments: one line for every operation, only ever added to.

The log of the whole project (.mrelay/runs.jsonl) keeps paths and results as they are and mixes all work; this one
belongs to the figure, goes wherever its history goes, and so holds no keys, no places on this computer, no names."""

from __future__ import annotations

import getpass
import re
from pathlib import Path

from ..core import audit

FILE = Path("moments") / "done.jsonl"
LONG, MANY = 300, 40  # signs of a text, things in a list
SECRET = re.compile(r"(?:^|_)(?:api_?key|key|token|secret|passw(?:or)?d|auth\w*|credentials?|cookie)$", re.I)
KEYS = re.compile(
    r"\b(?:sk|pk|rk|gh[opsu]|github_pat|hf|xox\w|AKIA)[-_]?[\w-]{16,}|(?<=Bearer )\S+|\b[0-9a-f]{32,}\b"
    r"|\b(?=\w*\d)(?=\w*[A-Z])\w{40,}\b",
)
PLACES = re.compile(  # a folder may have blanks in its name: then a separator still follows
    r"(?:(?<![A-Za-z])[A-Za-z]:|(?<![\w\\/:])[\\/]{2}(?=\w)|(?<![\w./:\\~])~?(?=/))"
    r"[\\/]*(?:[^\\/:*?\"'<>|\n]+[\\/]+)*([^\\/:*?\"'<>|\s，。；、]*)"
)


def clean(value, key="", people=None, short=True):
    """The same without keys, places on this computer and the name of who works on it; `short`: long things are cut."""
    people = {getpass.getuser(), Path.home().name} if people is None else people
    if isinstance(value, dict):
        return {clean(k, people=people, short=short): clean(q, k, people, short) for k, q in value.items()}
    if isinstance(value, list | tuple):
        rest = [f"…共 {len(value)} 个"] if short and len(value) > MANY else []
        return [clean(q, key, people, short) for q in (value[:MANY] if short else value)] + rest
    if not isinstance(value, str):
        return value if value is None or isinstance(value, bool | int | float) else str(type(value).__name__)
    if value and SECRET.search(key):
        return "***"
    value = PLACES.sub(lambda m: m[1], KEYS.sub("***", value))
    for name in people:
        if len(name) > 2:
            value = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "***", value)
    return value if not short or key == "words" or len(value) <= LONG else value[:LONG] + "…"


def add(home, row, again=None):
    """`again`: what is needed to do it once more, already without what must not leave this computer (story.portable)."""
    audit.append(home / FILE, clean(row) | ({"again": again} if again else {}))


def read(home):
    return audit.read(home / FILE)


def since(rows, number):
    """The parts that operations changed on the way to this moment."""
    return {p for row in rows if row["to"] == number for p in row.get("changed", ())}


def outside(before, now, explained):
    """The parts that differ though no operation touched them."""
    return [p for p in {**before, **now} if before.get(p) != now.get(p) and p not in explained]
