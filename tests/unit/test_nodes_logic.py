"""Property checks for node-graph edit validation. Pure Python: no bpy."""

import random

import pytest
from agent.nodes import logic


def _valid_op(rng: random.Random) -> dict:
    choice = rng.choice(["add_node", "remove_node", "set_inputs", "link", "unlink"])
    if choice == "add_node":
        return {"op": choice, "type": "ShaderNodeBsdfPrincipled", "name": "n" * rng.randint(1, 20)}
    if choice == "remove_node":
        return {"op": choice, "node": "Principled BSDF"}
    if choice == "set_inputs":
        return {"op": choice, "node": "Mix", "inputs": {"Factor": rng.random()}}
    if choice == "link":
        return {
            "op": choice,
            "from_node": "A",
            "from_socket": rng.randint(0, 3),
            "to_node": "B",
            "to_socket": "Base",
        }
    return {"op": choice, "to_node": "B", "to_socket": "Base"}


def test_random_valid_sequences_pass_and_keep_their_order():
    rng = random.Random(4)
    for _ in range(200):
        ops = [_valid_op(rng) for _ in range(rng.randint(1, logic.MAX_OPERATIONS))]
        out = logic.normalize_operations(ops)
        assert [o["op"] for o in out] == [o["op"] for o in ops]


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"op": "eval"}],
        [{"op": "add_node", "type": "os.system", "name": "x"}],
        [{"op": "add_node", "type": "ShaderNodeBsdfPrincipled", "name": "x" * 64}],
        [{"op": "remove_node", "node": "a", "extra": 1}],
        [{"op": "set_inputs", "node": "a", "inputs": {}}],
        [{"op": "link", "from_node": "a", "from_socket": "Out", "to_node": "b"}],
        [{"op": "link", "from_node": "a", "from_socket": -1, "to_node": "b", "to_socket": "In"}],
        [{"op": "unlink"}],
        [{"op": "remove_node", "node": "a"}] * (logic.MAX_OPERATIONS + 1),
    ],
)
def test_bad_sequences_are_refused(bad):
    with pytest.raises(ValueError):
        logic.normalize_operations(bad)


def test_socket_values_match_their_shape():
    assert logic.coerce_socket_value("VALUE", 2, "x") == 2.0
    assert logic.coerce_socket_value("RGBA", [1, 0, 0, 1], "x") == [1.0, 0.0, 0.0, 1.0]
    assert logic.coerce_socket_value("VECTOR", [0, 0, 1], "x") == [0.0, 0.0, 1.0]
    for raw, kind in ((True, "VALUE"), ("1", "VALUE"), ([1, 2], "RGBA"), (float("nan"), "VALUE")):
        with pytest.raises(ValueError):
            logic.coerce_socket_value(kind, raw, "x")
    with pytest.raises(ValueError):
        logic.coerce_socket_value("SHADER", 1.0, "x")


def test_read_is_bounded():
    items, cut = logic.bounded(list(range(logic.MAX_NODES + 3)))
    assert len(items) == logic.MAX_NODES and cut
    items, cut = logic.bounded(list(range(5)))
    assert items == [0, 1, 2, 3, 4] and not cut
