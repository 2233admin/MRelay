# SPDX-License-Identifier: GPL-3.0-only
"""The scorer of research/ablation: does it put heads into the right order, and say no where it must?
On the CC0 head of the add-on, without Blender; the same on the exam heads is research/ablation/proof.py."""

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).parents[2]
sys.path.insert(0, str(REPO / "research" / "ablation"))
import cases  # noqa: E402
import judge  # noqa: E402
import log  # noqa: E402
import run  # noqa: E402
import shape  # noqa: E402
import standin  # noqa: E402

HEADS = REPO / "src" / "mrelay" / "character" / "assets" / "heads"
MANY = 5000
FAULTS = [q for q in cases.TOLD["faults"] if q != "ring"]


@pytest.fixture(scope="module")
def head():
    with np.load(HEADS / "human.npz") as q:
        points, faces = q["points"].astype(float), q["faces"].tolist()
    return points, faces, json.loads((HEADS / "wires.json").read_text("utf-8"))["human"]


def corners(points, faces):
    return points[shape.flat(faces)[0]]


def f(head, made, limit="0.5%", seed=0):
    points, faces, marks = head
    return shape.compared(made, corners(points, faces), marks, seed, MANY)["head"][limit]["f"]


def test_distance_is_exact():
    luck = np.random.default_rng(3)
    points, tris = luck.random((300, 3)), luck.random((200, 3, 3))
    far, which = shape.nearest(points, tris)
    every = np.sqrt(shape._squared(points, tris))
    assert np.allclose(far, every.min(1)) and np.allclose(every[np.arange(300), which], far)
    a, b = luck.random((2, 400))  # against so many points on one triangle
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    t = tris[0]
    on = t[0] + a[:, None] * (t[1] - t[0]) + b[:, None] * (t[2] - t[0])
    brute = np.linalg.norm(points[:, None] - on, axis=2).min(1)
    exact = shape.nearest(points, tris[:1])[0]
    assert (exact <= brute + 1e-9).all() and (brute - exact).max() < 0.1


def test_the_answer_itself_is_perfect(head):
    points, faces, marks = head
    got = shape.compared(corners(points, faces), corners(points, faces), marks, many=MANY)
    for place in ("head", "eyes", "nose", "mouth", "jaw", "ears"):
        assert got[place]["0.5%"]["f"] == 1 and got[place]["off"] < 1e-9, place
    assert got["silhouette"] == 1


def test_worse_copies_fall_in_order_and_noise_is_small(head):
    points, faces, _ = head
    long, luck = shape.diagonal(points), np.random.default_rng(1)

    def moved(share):
        return f(head, corners(points + np.array([share * long, 0, 0]), faces))

    def noised(share):
        return f(head, corners(points + luck.normal(0, share * long, points.shape), faces))

    def scaled(share):
        return f(head, corners((points - points.mean(0)) * (1 + share) + points.mean(0), faces))

    for worse, much in ((moved, 1), (noised, 1), (scaled, 2)):
        first, second, third = (worse(much * q) for q in (0.0075, 0.015, 0.03))
        assert 0.97 > first > second + 0.05 and second > third + 0.05, worse.__name__
    smooth = [f(head, corners(standin.rebuilt(points, faces, n), faces)) for n in (1, 4, 16)]
    assert smooth[0] > smooth[1] > smooth[2]
    at_seeds = [f(head, corners(points + np.array([0.0075 * long, 0, 0]), faces), seed=s) for s in range(3)]
    assert np.ptp(at_seeds) < 0.02


def test_a_hole_costs_recall_and_only_recall(head):
    points, faces, _ = head
    kept = [q for q in faces if points[q].mean(0)[0] < 0.03]
    got = shape.compared(corners(points, kept), corners(points, faces), head[2], many=MANY)["head"]["2%"]
    assert got["precision"] == 1 and got["recall"] < 0.9


def test_triangles_lose_only_in_wiring(head):
    points, faces, _ = head
    cut = [[q[0], *pair] for q in faces for pair in itertools.pairwise(q[1:])]
    assert f(head, corners(points, cut)) == 1
    long = shape.diagonal(points)
    whole, worse = shape.wiring(points, faces, long), shape.wiring(points, cut, long)
    assert whole["quads"] == 1 and whole["on_loops"] > 0.3
    assert worse["quads"] == worse["on_loops"] == 0 and worse["irregular"] > whole["irregular"] + 0.3


def tube(around, high, closed=True):
    points = [[np.cos(a), np.sin(a), z] for z in range(high) for a in np.arange(around) / around * 2 * np.pi]
    return np.array(points), [
        [
            z * around + i,
            z * around + (i + 1) % around,
            (z + 1) * around + (i + 1) % around,
            (z + 1) * around + i,
        ]
        for z in range(high - 1)
        for i in range(around - (not closed))
    ]


def test_loops():
    assert shape.loops(tube(8, 4)[1]).all()
    assert not shape.loops(tube(8, 4, closed=False)[1]).any()
    _, faces = tube(8, 4)
    faces[0] = faces[0][:3]  # one triangle breaks its own ring and no other
    assert shape.loops(faces).tolist() == [False] * 8 + [True] * 16


def test_movement():
    points, faces = tube(12, 6)
    assert shape.movement(points, points, faces) is None
    turned = points @ np.array([[0.9, 0.436, 0], [-0.436, 0.9, 0], [0, 0, 1]])
    assert shape.movement(points, turned, faces) == {"over": 0, "torn": 0}
    far = points.copy()
    far[12:24, 2] += 30  # one ring runs away
    assert shape.movement(points, far, faces)["torn"] > 0.9


@pytest.mark.parametrize("fault", FAULTS)
def test_a_repair_that_spoils_the_rest_is_worse_than_leaving_it(head, fault):
    points, faces, marks = head
    *start, amount = cases.faulty(points, faces, marks, fault, 1)
    answer, amount, net = corners(points, faces), amount[shape.flat(faces)[0]].max(1), {}
    for how in ("perfect", "half", "nothing", "damage", "rebuilt"):
        made = corners(*standin.made(how, points, faces, marks, fault, 1))
        got = shape.mended(made, corners(*start), answer, amount, shape.diagonal(points), many=MANY // 2)
        net[how] = got["net"]
        if how in ("perfect", "damage"):
            assert got["fixed"] > 0.95
    assert net["perfect"] > 0.99 and abs(net["nothing"]) < 0.03
    assert net["nothing"] < net["half"] < net["perfect"]
    assert max(net["damage"], net["rebuilt"]) < net["nothing"] - 0.1


def test_a_broken_ring_is_mended_by_its_wires(head):
    points, faces, marks = head
    *start, amount = cases.faulty(points, faces, marks, "ring", 1)
    assert np.array_equal(start[0], points) and start[1] != faces

    def net(points, faces):
        got = run.judge(head, {"points": points, "faces": faces}, start, amount, many=MANY, brief=True)
        return got["repair"]["net"]

    assert net(points, faces) > 0.99 and abs(net(*start)) < 0.01
    assert net(standin.rebuilt(points, faces), faces) < 0


def test_faults_are_the_same_for_the_same_seed_and_others_for_another(head):
    one, same, other = (cases.faulty(*head, "ear", s)[0] for s in (1, 1, 2))
    assert np.array_equal(one, same) and not np.array_equal(one, other)


def test_groups_differ_only_in_what_is_switched():
    parts, groups = run.TOLD["parts"], run.TOLD["groups"]
    assert set(groups["all"]) == set(parts)
    whole = run.prompt("repair", "all", 1.6).splitlines()
    for part in parts:
        if part == "walk":
            continue
        group = f"no_{part}"
        assert [p for p in groups["all"] if p != part] == groups[group]
        less = run.prompt("repair", group, 1.6)
        gone = [q for q in whole if q not in less.splitlines()]
        assert gone == [f"- {q}" for q in parts[part]["prompt"]]
        said = log.plain(less + (run.skill(group) if part != "skill" else ""))
        assert not [w for w in parts[part]["words"] if log.plain(w) in said], part
    assert "asset." not in run.prompt("whole", "bare", 1.6)


def test_the_fault_is_not_told():
    text = run.prompt("repair", "bare", 1.6).lower()
    assert not [q for q in ("forehead", "ring", "ear root", "hollow", "crease") if f" {q}" in text]


def test_exam_heads():
    used = {h["of"] for h in cases.TOLD["heads"].values()}
    assert not used & {"lady", "maid"}
    for bad in ("d", "a.brow", "a.hair.1", "a.brow.x"):
        with pytest.raises(ValueError, match="no case"):
            cases.split(bad)


def test_logs(tmp_path):
    codex = [
        {"type": "item.completed", "item": {"type": "agent_message", "text": "D:/repo/x/miss.blend"}},
        {
            "type": "item.completed",
            "item": {"type": "command_execution", "command": "cat /d/runs/r1/a.py && ls ../"},
        },
        {"type": "item.completed", "item": {"type": "command_execution", "command": "cat 'D:\\repo\\x\\y'"}},
        {
            "type": "turn.completed",
            "usage": {"input_tokens": 9, "cached_input_tokens": 4, "output_tokens": 2},
        },
    ]
    path = tmp_path / "run.jsonl"
    path.write_text("not json\n" + "\n".join(map(json.dumps, codex)), "utf-8")
    assert log.read(path) == {"tokens": {"in": 9, "cached": 4, "out": 2}, "calls": 2}
    got = log.strayed(path, Path("D:/runs/r1"), ["D:\\repo"], ["miss"])
    assert got == {"answers": ["d:/repo"], "outside": ["../", "d:/repo/x/y"]}
    tool = {"type": "tool_use", "input": {"file_path": "D:/repo/src/miss.blend"}}
    use = {
        "input_tokens": 1,
        "cache_read_input_tokens": 5,
        "cache_creation_input_tokens": 2,
        "output_tokens": 3,
    }
    claude = [{"type": "assistant", "message": {"content": [tool]}}, {"type": "result", "usage": use}]
    path.write_text("\n".join(map(json.dumps, claude)), "utf-8")
    assert log.read(path) == {"tokens": {"in": 8, "cached": 5, "out": 3}, "calls": 1}
    assert "miss.blend" in log.strayed(path, Path("D:/runs/r1"), [], ["miss"])["answers"]


def test_a_run_inside_a_checkout_or_beside_the_answers_is_refused(tmp_path):
    with pytest.raises(run.Refused, match="checkout"):
        run.prepare("a", "bare", REPO / "runs" / "x", tmp_path / "vault", ["none"])
    with pytest.raises(run.Refused, match="apart"):
        run.prepare("a", "bare", tmp_path / "vault" / "x", tmp_path / "vault", ["none"])


def test_what_was_switched_off_is_found_if_it_lies_in_the_folder(tmp_path):
    (tmp_path / "PROMPT.md").write_text(run.prompt("repair", "all", 1.6), "utf-8")
    assert run.leaks(tmp_path, "bare", tmp_path / "vault")
    (tmp_path / "PROMPT.md").write_text(run.prompt("repair", "bare", 1.6), "utf-8")
    assert not run.leaks(tmp_path, "bare", tmp_path / "vault")
    (tmp_path / "x.blend").write_bytes((cases.FIGURES / "miss.blend").read_bytes())
    assert "finished head miss" in run.leaks(tmp_path, "bare", tmp_path / "vault")[0]


def test_a_judge_is_right_only_if_the_order_does_not_matter():
    good = {"a": 3, "b": 2, "c": 1}
    pairs = [("drawing", "a", "b"), ("drawing", "b", "c"), ("drawing", "a", "c")]

    def sees(_, one, two):
        return 1 if good[one] > good[two] else 2

    assert judge.counted(sees, pairs) == {"pairs": 3, "right": 3, "wrong": 0, "torn": 0, "share": 1}
    assert judge.counted(lambda *q: 3 - sees(*q), pairs)["wrong"] == 3
    first = judge.counted(lambda *_: 1, pairs)
    assert (first["right"], first["torn"]) == (0, 3)
    with pytest.raises(ValueError, match="1 or 2"):
        judge.counted(lambda *_: 0, pairs)
    command = [
        sys.executable,
        "-c",
        "import sys; a = sys.argv; print(1 + (a[1] > a[2]))",
        "{one}",
        "{two}",
    ]
    assert judge.counted(judge.by_command(command), pairs)["right"] == 3


def test_gain():
    assert shape.gained(0.8, 1) == 1 and shape.gained(0.8, 0.8) == 0 and shape.gained(0.5, 0.25) == -0.5
    assert shape.gained(1, 0.9) is None


def test_versions_on_the_way_are_kept(tmp_path):
    script = "import time; open('a.blend','w').write('1'); time.sleep(3); open('a.blend','w').write('2')"
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "start.blend").write_text("0")
    look, run.LOOK = run.LOOK, 0.5
    try:
        command = [sys.executable, "-c", script]
        code, _, order = run.launch(command, tmp_path / "run", None, 60, tmp_path / "kept")
    finally:
        run.LOOK = look
    assert code == 0 and [q["file"] for q in order] == ["a.blend", "a.blend"]
    assert [q.read_text() for q in sorted((tmp_path / "kept").iterdir())] == ["1", "2"]


def test_a_run_ends_when_its_time_is_up(tmp_path):
    look, run.LOOK = run.LOOK, 0.3
    try:
        command = [sys.executable, "-c", "import time; time.sleep(60)"]
        code, seconds, _ = run.launch(command, tmp_path, None, 1, tmp_path / "kept")
    finally:
        run.LOOK = look
    assert code is None and seconds < 30


@pytest.fixture(scope="module")
def verdicts(head):
    points, faces, _ = head
    cut = [[q[0], *pair] for q in faces for pair in itertools.pairwise(q[1:])]
    made = {"itself": (points, faces), "cut": (points, cut), "flat": (points * np.array([1, 0.8, 1]), faces)}
    return {k: run.judge(head, {"points": p, "faces": f}, many=MANY)["verdict"] for k, (p, f) in made.items()}


def test_three_verdicts_stand_side_by_side(verdicts):
    assert verdicts["itself"] == {"shape": [], "wiring": [], "look": [], "passed": True}
    cut = verdicts["cut"]
    assert cut["wiring"] and not cut["shape"] and not cut["look"] and not cut["passed"]
    flat = verdicts["flat"]
    assert flat["shape"] and not flat["wiring"] and not flat["passed"]


def test_every_limit_says_where_it_comes_from():
    for kind in ("shape", "wiring", "look", "movement", "repair"):
        for name, (way, limit, source) in run.LIMITS[kind].items():
            assert way in ("least", "most") and limit >= 0 and len(source) > 5, name


def test_a_repair_that_leaves_the_ring_broken_fails_in_wiring(head):
    points, faces, marks = head
    *start, amount = cases.faulty(points, faces, marks, "ring", 1)
    told = run.judge(head, {"points": start[0], "faces": start[1]}, start, amount, many=MANY)
    assert json.loads(json.dumps(told)) and "verdict" in told  # all of it goes into the ledger
    got = told["verdict"]
    assert got["wiring"] and not got["shape"] and not got["look"] and not got["passed"]


def test_held_cases_are_refused_without_being_asked_for(tmp_path):
    assert [cases.is_held(q) for q in ("a", "a.brow.1", "c", "c.brow.1", "a.ring.1")] == [
        False,
        False,
        True,
        True,
        True,
    ]
    row = run.one("c", "bare", "standin", 1, ["none"], tmp_path / "runs", tmp_path / "vault")
    assert row["status"] == "refused" and "--held" in row["why"] and row["tool"]
    assert log.rows(tmp_path / "vault" / "ledger.jsonl") == [row]
    assert run.held_before(tmp_path / "vault") == 0
