"""Catalog ids and parameters against the operations modules actually register.

Entries whose module is not in this branch are skipped; once a module lands its entries are strict.
"""

from pathlib import Path

import pytest

bpy = pytest.importorskip("bpy")

from mrelay.ui import catalog  # noqa: E402  conftest puts src on sys.path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "mrelay"
# Announced in another PR and not merged yet; remove an id here once it lands.
PENDING = {"interaction.drop_in"}


def module_present(ident: str) -> bool:
    return (PACKAGE / catalog.MODULE_OF_PREFIX[ident.split(".")[0]] / "logic.py").is_file()


def test_every_prefix_has_a_module():
    assert {i.split(".")[0] for i in catalog.EXPECTED} <= set(catalog.MODULE_OF_PREFIX)
    assert set(catalog.PASSED) <= catalog.EXPECTED
    assert not (catalog.NOT_DRAWN & catalog.EXPECTED)


@pytest.mark.parametrize("ident", sorted(catalog.EXPECTED))
def test_entry_matches_registered_operation(enabled, ident):
    from mrelay.core.ops import REGISTRY

    if ident in PENDING:
        pytest.skip("announced in another PR")
    if not module_present(ident):
        pytest.skip(f"{catalog.MODULE_OF_PREFIX[ident.split('.')[0]]} not in this branch")
    op = REGISTRY.get(ident)
    params = {p.name: p for p in op.params}
    for e in catalog.ENTRIES.values():
        if e.id == ident:
            assert set(e.props) <= set(params), (e.key, set(e.props) - set(params))
            for name, value in e.props.items():
                params[name].validate(value)
    passed = set(catalog.PASSED.get(ident, ()))
    assert passed <= set(params), (ident, passed - set(params))


def test_not_drawn_ids_are_registered(enabled):
    from mrelay.core.ops import REGISTRY

    for ident in catalog.NOT_DRAWN:
        if module_present(ident):
            REGISTRY.get(ident)


RESTORED = {
    "lookdev.replace_region",
    "generation.list_models",
    "generation.check_services",
    "scene.link_selected",
    "scene.open_map",
    "scene.sync_map",
}


def test_restored_operations_are_drawn_and_checked_strictly(enabled):
    from mrelay.core.ops import REGISTRY

    assert RESTORED <= catalog.EXPECTED
    assert not (RESTORED & (PENDING | catalog.NOT_DRAWN))
    for ident in RESTORED:
        assert module_present(ident), ident
        assert REGISTRY.get(ident).id == ident
    assert catalog.ENTRIES["interaction.drop_in"].label == "模型落地"
