"""Property checks for the squad rules. Pure Python: no bpy."""

import random

import pytest

from mrelay.agent.squad import logic


def _steps(rng: random.Random, count: int) -> list[dict]:
    targets = ["Cube", "Light", "Camera", "", "Sphere", "Floor"]
    out = []
    for i in range(count):
        target = rng.choice(targets)
        params = {"object": target} if target else {}
        out.append({"op": "geometry.add_primitive", "params": {**params, "n": i}})
    return out


@pytest.mark.parametrize("seed", range(30))
def test_assign_places_every_step_once_in_order(seed):
    rng = random.Random(seed)
    steps = _steps(rng, rng.randint(1, 25))
    roles = rng.randint(1, logic.MAX_ROLES)
    groups = logic.assign(steps, roles)
    placed = [step for group in groups for step in group]
    assert sorted(s["params"]["n"] for s in placed) == list(range(len(steps)))
    assert len(groups) <= min(roles, len({logic.target_of(s) for s in steps}))
    for group in groups:
        indices = [s["params"]["n"] for s in group]
        assert indices == sorted(indices)


def test_same_target_stays_in_one_role():
    steps = [
        {"op": "a.b", "params": {"object": "Cube"}},
        {"op": "a.c", "params": {"object": "Light"}},
        {"op": "a.d", "params": {"object": "Cube"}},
    ]
    groups = logic.assign(steps, 3)
    homes = [i for i, g in enumerate(groups) for s in g if s["params"]["object"] == "Cube"]
    assert len(set(homes)) == 1 and len(groups) == 2


def test_assign_rejects_bad_role_counts():
    with pytest.raises(ValueError):
        logic.assign([{"op": "a.b"}], 0)
    with pytest.raises(ValueError):
        logic.assign([{"op": "a.b"}], logic.MAX_ROLES + 1)


@pytest.mark.parametrize("seed", range(30))
def test_conflicts_flags_exactly_the_overlapping_later_handoffs(seed):
    rng = random.Random(seed)
    names = ["A", "B", "C", "D", "E"]
    accepted = [set(rng.sample(names, rng.randint(0, 3))) for _ in range(rng.randint(0, 5))]
    expected, seen = [], set()
    for index, group in enumerate(accepted):
        if group & seen:
            expected.append(index)
        else:
            seen |= group
    assert logic.conflicts(accepted) == expected


def test_stale_reason_for_each_kind_of_change():
    current = {"Cube": "aa", "Light": "bb"}
    assert logic.stale_reason({"Cube": "aa"}, current) == ""
    assert "被修改" in logic.stale_reason({"Cube": "zz"}, current)
    assert "出现" in logic.stale_reason({"Light": None}, current)
    assert logic.stale_reason({"Sphere": None}, current) == ""
    assert "被修改" in logic.stale_reason({"Gone": "aa"}, current)


def test_verify_evidence_is_required_and_must_pass():
    assert logic.verify_ok([]) == (False, "没有验证证据")
    assert logic.verify_ok([{"op": "verify.naming", "ok": True}]) == (True, "")
    ok, reason = logic.verify_ok([{"op": "verify.grounded", "ok": False}])
    assert ok is False and "verify.grounded" in reason


def test_judge_rejects_failed_steps_even_with_passing_evidence():
    handoff = logic.Handoff(role="r1", sandbox="s", input_version="v", input_objects={})
    handoff = logic.judge(handoff, False, [{"op": "verify.naming", "ok": True}])
    assert handoff.accepted is False and handoff.status == "rejected"


def test_handoff_round_trips_through_json_shape():
    handoff = logic.Handoff(
        role="r1",
        sandbox="Scene__x_r1",
        input_version="0123456789abcdef",
        input_objects={"Cube": "aa"},
        steps=[{"op": "a.b", "ok": True}],
        changed=["Cube"],
    )
    handoff = logic.judge(handoff, True, [{"op": "verify.naming", "ok": True}])
    again = logic.Handoff.from_dict(handoff.to_dict())
    assert again == handoff and again.accepted


def test_input_version_depends_on_content_not_order():
    a = {"Cube": "aa", "Light": "bb"}
    b = {"Light": "bb", "Cube": "aa"}
    assert logic.input_version(a) == logic.input_version(b)
    assert logic.input_version(a) != logic.input_version({"Cube": "cc", "Light": "bb"})


def test_run_ids_are_twelve_hex_digits():
    assert logic.valid_run_id(logic.new_run_id())
    assert not logic.valid_run_id("../etc")


@pytest.mark.parametrize("seed", range(20))
def test_changed_versions_is_the_symmetric_difference_of_digests(seed):
    rng = random.Random(seed)
    names = ["A", "B", "C", "D"]
    old = {n: rng.choice("xy") for n in names if rng.random() < 0.7}
    new = {n: rng.choice("xy") for n in names if rng.random() < 0.7}
    expected = sorted(n for n in names if old.get(n) != new.get(n))
    assert logic.changed_versions(old, new) == expected
    assert logic.changed_versions(old, old) == []


def test_translate_maps_only_object_names():
    names = {"Cube": "Cube.001", "Light": "Light.001"}
    out = logic.translate({"object": "Cube", "objects": "Cube, Light, Nope", "name": "Cube"}, names)
    assert out == {"object": "Cube.001", "objects": "Cube.001, Light.001, Nope", "name": "Cube"}
    assert logic.translate({"objects": ""}, names) == {"objects": ""}
