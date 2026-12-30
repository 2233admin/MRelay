"""The loop that brings a hair recipe closer to the drawing by itself: change one thing, build, measure, keep what is
better, and remember which kind of change pays, so that the next head starts with those.

Nothing here knows Blender: `measure(pieces)` builds and answers {"score", "faults", "blame": {lock: {"over", "bare" or "form": pixels}}}."""

import json
import math
import time
from itertools import pairwise

from .cage import TIP

# How far a change goes at first, by kind; halved whenever nothing at that size helps.
SIZES = {"to.x": 12, "to.y": 12, "seam.x": 12, "seam.off": 0.05, "off": 0.05, "taper": 0.4, "hook": 6}
SMALLEST = 0.25  # of the first size
WAVE = 0.004  # what one degree costs that the side of a lock turns to and fro more than in the drawing
ROOM = 60  # pixels a single lock may get worse while the whole gets better
IDLE = 60  # builds without a gain at the smallest size: no single number helps
LEAST = 0.0015  # a smaller gain is noise of the pixels
OFF_READ = {"to": 15, "seam": 25}  # pixels of the drawing
LIMITS = {"off": (-0.05, 0.6), "taper": (1.2, 4), "hook": (0, 40)}
STRAY = 0.004  # what it costs to move a point 10 pixels off what was read in the drawing, squared


def locks_of(pieces):
    """{name of a lock: (piece, part, number in it)}; the locks of a mirrored part lead to the one they mirror."""
    out = {}
    for piece, spec in pieces.items():
        parts = spec["cage"].get("parts", [spec["cage"]])
        for p, part in enumerate(parts):
            if "mirror" in part:
                old, new = part.get("rename", ["", ""])
                own = not isinstance(part["mirror"], list)  # else [name of another piece, number]
                name, n = (piece, part["mirror"]) if own else part["mirror"]
                source = pieces[name]["cage"].get("parts", [pieces[name]["cage"]])
                for k, lock in enumerate(source[n - 1]["locks"]):
                    out[str(lock.get("name", k + 1)).replace(old, new)] = (name, n - 1, k)
            else:
                for k, lock in enumerate(part["locks"]):
                    out[str(lock.get("name", k + 1))] = (piece, p, k)
    return out


def shape(pieces):
    """What has to be alike for two recipes to be compared point by point."""
    out = {}
    for name, spec in pieces.items():
        out[name] = [
            "mirror"
            if "mirror" in q
            else [[len(r["seams"]) for r in q["top"]], ["to" in x for x in q["locks"]]]
            for q in spec["cage"].get("parts", [spec["cage"]])
        ]
    return out


def _part(pieces, piece, p):
    cage = pieces[piece]["cage"]
    return cage["parts"][p] if "parts" in cage else cage


def moves(pieces, blame, memory):
    """What to try, the most promising first: (kind, (piece, part, lock or seam), way, {what it is remembered by: share}).

    First the locks with the largest mistakes, and for each what has paid so far for such a mistake: a lock that hides
    the face ("over"), leaves it bare ("bare") or has a poor form ("form") wants different changes. Moving a seam away
    from the lock's middle is "wider", towards it "slimmer"; both ways of every change are remembered by themselves."""
    where, owed = locks_of(pieces), {}
    for lock, wrong in blame.items():
        if lock in where:
            for why, size in wrong.items():
                owed[where[lock], why] = owed.get((where[lock], why), 0) + size
    out = {}
    for ((piece, p, k), why), size in owed.items():
        part = _part(pieces, piece, p)
        lock = part["locks"][k]
        kinds = ["to.x", "to.y", "off", "taper", "hook"] if "to" in lock else ["off", "taper", "hook"]
        spots = [
            (kind, (piece, p, k), way, f"{kind} {'+' if way > 0 else '-'}")
            for kind in kinds
            for way in (1, -1)
        ]
        for seam in (k, k + 1):
            if all(seam < len(row["seams"]) for row in part["top"]):
                for way in (1, -1):
                    wider = (way > 0) == (seam > k)
                    spots.append(("seam.x", (piece, p, seam), way, "wider" if wider else "slimmer"))
                    spots.append(("seam.off", (piece, p, seam), way, f"seam.off {'+' if way > 0 else '-'}"))
        for kind, at, way, name in spots:
            told = memory.get(f"{why}: {name}", {})
            pays = (told.get("gain", 0) + 0.004) / (told.get("tried", 0) + 2)
            worth, names = out.get((kind, at, way), (0, {}))
            out[kind, at, way] = (worth + size * pays, names | {f"{why}: {name}": size})
    return [(*m, out[m][1]) for m in sorted(out, key=lambda m: -out[m][0])]


def moved(pieces, kind, at, by):
    """The pieces with one thing changed, or None where that would leave the limits."""
    pieces = json.loads(json.dumps(pieces))
    piece, p, k = at
    part = _part(pieces, piece, p)
    if kind.startswith("seam"):
        rows = part["top"]
        for r, row in enumerate(rows):
            share = ((r + 1) / len(rows)) ** 1.5  # the roots stay where they are
            if kind == "seam.x":
                row["seams"][k][0] = round(row["seams"][k][0] + by * share, 2)
            else:
                if not isinstance(row["off"], list):
                    row["off"] = [row["off"]] * len(row["seams"])
                row["off"][k] = round(row["off"][k] + by * share, 4)
                if not LIMITS["off"][0] <= row["off"][k] <= LIMITS["off"][1]:
                    return None
        if kind == "seam.x":  # seams never cross
            for row in rows:
                across = [q[0] for q in row["seams"]]
                if any(b - a < 1 for a, b in pairwise(across)):
                    return None
        return pieces
    lock = part["locks"][k]
    if kind in ("to.x", "to.y"):
        lock["to"] = [round(q + by * (i == (kind == "to.y")), 2) for i, q in enumerate(lock["to"])]
        return pieces
    now = lock.get(kind, (part.get("tip") or {}).get(kind, ({"off": 0.1} | TIP)[kind]))
    lock[kind] = round(now + by, 4)
    low, high = LIMITS[kind]
    return pieces if low <= lock[kind] <= high else None


def strayed(pieces, read):
    """The cost of having left the points that were read in the drawing, and infinite beyond what a reading can be off:
    a point of a lock is clear to see, a seam between two locks less so."""
    cost, count = 0.0, 0
    for piece in pieces:
        both = [spec[piece]["cage"].get("parts", [spec[piece]["cage"]]) for spec in (pieces, read)]
        for now, then in zip(*both, strict=True):
            if "mirror" in now:
                continue
            for a, b in zip(now["locks"], then["locks"], strict=True):
                if "to" in a and "to" in b:
                    apart = math.dist(a["to"], b["to"])
                    if apart > OFF_READ["to"]:
                        return math.inf
                    cost, count = cost + apart**2, count + 1
            for row, old in zip(now["top"], then["top"], strict=True):
                for a, b in zip(row["seams"], old["seams"], strict=True):
                    apart = math.dist(a, b)
                    if apart > OFF_READ["seam"]:
                        return math.inf
                    cost, count = cost + apart**2, count + 1
    return STRAY * cost / max(count, 1) / 100


def _waving(points):
    """Degrees by which a line turns against its own way: 0 for a straight line and for any plain curve."""
    ways = [math.atan2(b[1] - a[1], b[0] - a[0]) for a, b in pairwise(points) if math.dist(a, b) > 1e-6]
    turns = [math.degrees((b - a + math.pi) % math.tau - math.pi) for a, b in pairwise(ways)]
    return min(sum(t for t in turns if t > 0), -sum(t for t in turns if t < 0))


def waves(pieces):
    """How wavy both sides of every lock are down to its point, in the drawing and in how far they stand off the head:
    {(piece, part, lock, side): degrees}.

    Overlap with the drawing says nothing about it: a seam can gain by wriggling after every pixel."""
    out = {}
    for piece, spec in pieces.items():
        for p, part in enumerate(spec["cage"].get("parts", [spec["cage"]])):
            if "mirror" in part:
                continue
            unit = (part.get("pixels") or [0, 0, 0.01])[2] or 0.01
            for k, lock in enumerate(part["locks"]):
                for side in (k, k + 1):
                    rows = [r for r in part["top"] if side < len(r["seams"])]
                    line = [r["seams"][side] for r in rows]
                    off = [r["off"][side] if isinstance(r["off"], list) else r["off"] for r in rows]
                    if "to" in lock:
                        line, off = [*line, lock["to"]], [*off, lock.get("off", off[-1])]
                    down = [0.0]
                    for a, b in pairwise(line):
                        down.append(down[-1] + math.dist(a, b) * unit)
                    out[piece, p, k, side] = _waving(line) + _waving(list(zip(down, off, strict=True)))
    return out


def _owes(told):
    return {lock: wrong.get("over", 0) + wrong.get("bare", 0) for lock, wrong in told["blame"].items()}


def run(pieces, read, measure, memory, seconds, scale=1.0, clock=time.monotonic):
    """Improve until the time is up or nothing helps: {"pieces", "told", "state", "kept", "builds", "scale"}.

    `state` is "more" when time ran out and "stuck" when no single change of any size helps any more. `memory` is
    {"mistake: change": {"tried", "kept", "gain"}} and is updated in place."""
    until = clock() + seconds
    told = measure(pieces)

    def cost(new):
        return strayed(new, read) + WAVE * sum(max(x - calm[k] - 3, 0) for k, x in waves(new).items())

    calm = waves(read)  # what the drawing itself has is no fault
    worth = told["score"] - cost(pieces)
    least = _owes(told)  # the best every lock has been: a better mean must not hide a worse part
    faults, kept, builds = told["faults"], [], 1

    def end(state):
        # A whole run without a gain at this size: the next one starts with a smaller.
        after = max(scale / 2, SMALLEST) if state == "more" and not kept else max(scale, SMALLEST)
        idle = state == "more" and not kept and scale <= SMALLEST and builds >= IDLE
        return {
            "pieces": pieces,
            "told": told,
            "state": "stuck" if idle else state,
            "kept": kept,
            "builds": builds,
            "scale": after,
        }

    while scale >= SMALLEST:
        helped = False
        done = set()
        for kind, at, way, names in moves(pieces, told["blame"], memory):
            if (kind, at) in done:  # the other way has just helped
                continue
            by = way * SIZES[kind] * scale
            while True:  # what helped once is tried again at once
                if clock() > until:
                    return end("more")
                new = moved(pieces, kind, at, by)
                if new is None or strayed(new, read) == math.inf:
                    break
                notes = [memory.setdefault(n, {"tried": 0, "kept": 0, "gain": 0.0}) for n in names]
                for note in notes:
                    note["tried"] += 1
                builds += 1
                try:
                    seen = measure(new)
                except ValueError:
                    break
                owes = _owes(seen)
                if any(size > least.get(lock, 0) + ROOM for lock, size in owes.items()):
                    break
                value = seen["score"] - cost(new)
                fewer = seen["faults"] < faults
                if seen["faults"] > faults or not (value > worth + LEAST or (fewer and value > worth - 0.03)):
                    break
                for note in notes:
                    note["kept"] += 1
                    note["gain"] = round(note["gain"] + max(value - worth, 0) / len(notes), 5)
                kept.append(
                    {"kind": kind, "at": list(at), "by": round(by, 4), "score": round(seen["score"], 4)}
                )
                pieces, told, worth, faults = new, seen, value, seen["faults"]
                least = {n: min(owes.get(n, 0), least.get(n, 0)) for n in {*owes, *least}}
                helped = True
                done.add((kind, at))
        if not helped:
            scale /= 2
    return end("stuck")
