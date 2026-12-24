import pytest

from mrelay.asset import logic


def record(topology="t1", shape="s1"):
    return {"file": "v.blend", "topology": topology, "shape": shape, "objects": [], "look": [], "passes": 4}


def done(*idents):
    sheet = logic.new("doll", "character")
    for ident in idents:
        logic.publish(sheet, logic.step("character", ident), record())
        yes(sheet, ident)
    return sheet


def yes(sheet, ident):
    if logic.step("character", ident).signoff:
        logic.approve(sheet, logic.step("character", ident), "可以")


def state(sheet, ident):
    return logic.state(sheet, logic.step("character", ident))[0]


def test_one_step_at_a_time_in_order():
    sheet = logic.new("doll", "character")
    order = []
    while todo := logic.upcoming(sheet):
        order.append(todo["step"])
        logic.publish(sheet, logic.step("character", todo["step"]), record())
        yes(sheet, todo["step"])
    assert order == [s.id for s in logic.steps("character")]


def test_a_step_waits_for_what_it_needs():
    sheet = done("plan")
    assert state(sheet, "hair") == "blocked"
    with pytest.raises(ValueError, match="先发布"):
        logic.publish(sheet, logic.step("character", "hair"), record())


@pytest.mark.parametrize(("change", "expected"), [({"topology": "t2"}, "redo"), ({"shape": "s2"}, "recheck")])
def test_changing_the_base_sends_later_steps_back(change, expected):
    sheet = done("plan", "base", "face", "hair")
    logic.publish(sheet, logic.step("character", "base"), record(**change))
    assert state(sheet, "face") == state(sheet, "hair") == expected
    assert logic.upcoming(sheet)["step"] == "base"  # the new base has to be seen first
    yes(sheet, "base")
    assert logic.upcoming(sheet)["step"] == "face"
    logic.publish(
        sheet, logic.step("character", "face"), record()
    )  # still fits: the same part may be confirmed
    yes(sheet, "face")
    assert state(sheet, "face") == "done"


def test_a_note_reopens_the_step_until_something_changes():
    sheet = done("plan", "base", "face")
    face = logic.step("character", "face")
    logic.note(sheet, face, "睫毛要一整片")
    assert logic.upcoming(sheet)["why"] == "睫毛要一整片"
    with pytest.raises(ValueError, match="一模一样"):
        logic.publish(sheet, face, record())
    logic.publish(sheet, face, record(shape="s2"))
    assert state(sheet, "face") == "review"
    yes(sheet, "face")
    assert state(sheet, "face") == "done" and sheet["steps"]["face"]["notes"][0]["done"] == 2


def test_every_object_has_one_owner():
    names = ["Doll.Body", "Doll.Head", "Doll.Lash.L", "Hair.Front", "Doll.Rig"]
    found = {s.id: logic.owned(s, names) for s in logic.steps("character") if s.id != "rig"}
    assert (
        found["base"] == ["Doll.Body", "Doll.Head"]
        and found["face"] == ["Doll.Lash.L"]
        and found["hair"] == ["Hair.Front"]
    )


def test_nothing_is_built_on_a_base_the_user_has_not_approved():
    sheet = done("plan")
    base, face = logic.step("character", "base"), logic.step("character", "face")
    logic.publish(sheet, base, record())
    with pytest.raises(ValueError, match="还没认可"):
        logic.publish(sheet, face, record())
    with pytest.raises(ValueError, match="原话"):
        logic.approve(sheet, base, " ")
    logic.approve(sheet, base, "可以")
    logic.publish(sheet, face, record())
    logic.publish(sheet, base, record(shape="s2"))
    assert state(sheet, "base") == "review"  # a yes is for one version only


def prints(move=0.0, flow="f1"):
    return {"exact": f"{move}{flow}", "flow": flow, "box": [move, 0, 0, 1 + move, 1, 1]}


def through(sheet, now, count):
    base = logic.step("character", "base")
    for _ in range(count):
        for ident in now:
            sheet["parts"].setdefault("base", {}).setdefault(ident, {})["shown"] = now[ident]["exact"]
            logic.mark(sheet, base, now, ident, "看过")


def test_every_region_is_listed_once_and_says_what_to_look_for():
    idents = [p["id"] for p in logic.REGIONS["base"]]
    assert sorted(idents) == sorted(logic.BREAKDOWN["order"]) and len(set(idents)) == len(idents)
    for p in [*logic.REGIONS["base"], *logic.BREAKDOWN["each"].values()]:
        assert all(p[k] for k in logic.PASSES)


def test_the_whole_goes_before_the_detail():
    sheet, base = logic.new("doll", "character"), logic.step("character", "base")
    now = {"neck": prints(), "chest": prints()}
    with pytest.raises(ValueError, match="看过现在"):
        logic.mark(sheet, base, now, "neck", "看过")
    sheet["parts"] = {"base": {"neck": {"shown": now["neck"]["exact"]}}}
    assert logic.mark(sheet, base, now, "neck", "粗细对") == "form"
    with pytest.raises(ValueError, match="胸"):
        logic.mark(sheet, base, now, "neck", "结构对")


@pytest.mark.parametrize(
    ("change", "left"), [(prints(0.01), 3), (prints(flow="f2"), 2), (prints(0.2), 0), (prints(), 4)]
)
def test_a_change_reopens_that_part_only(change, left):
    sheet, base = logic.new("doll", "character"), logic.step("character", "base")
    now = {"neck": prints(), "chest": prints()}
    through(sheet, now, 4)
    assert logic.progress(sheet, base, now | {"neck": change}) == {"neck": left, "chest": 4}


def test_an_approved_rough_step_goes_on_but_nothing_builds_on_it():
    sheet, base = done("plan"), logic.step("character", "base")
    logic.publish(sheet, base, record() | {"passes": 1})
    logic.approve(sheet, base, "大形可以")
    assert logic.upcoming(sheet)["step"] == "base" and state(sheet, "face") == "blocked"
    with pytest.raises(ValueError, match="一模一样"):
        logic.publish(sheet, base, record() | {"passes": 1})
    logic.publish(sheet, base, record())
    assert state(sheet, "base") == "review"  # the finished one needs its own yes


def test_an_asset_from_before_the_split_goes_on():
    sheet = logic.new("doll", "character")
    del sheet["parts"]
    for ident in ("plan", "base"):
        logic.publish(
            sheet, logic.step("character", ident), {k: v for k, v in record().items() if k != "passes"}
        )
        yes(sheet, ident)
    assert logic.upcoming(sheet)["step"] == "face"
