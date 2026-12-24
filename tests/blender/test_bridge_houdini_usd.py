"""Run with hython: `hython -m pytest tests/blender/test_bridge_houdini_usd.py`. Writes no HIP file."""

import runpy
import tempfile
from pathlib import Path

import pytest

hou = pytest.importorskip("hou")
from pxr import Usd, UsdGeom  # noqa: E402

BRIDGE = (
    Path(__file__).resolve().parents[2] / "src" / "mrelay" / "delivery" / "bridges" / "USD" / "houdini_usd.py"
)


def test_sublayer_attach_is_isolated_and_non_destructive():
    attach = runpy.run_path(str(BRIDGE))["attach"]
    net = hou.node("/stage")
    before = set(net.children())
    with tempfile.TemporaryDirectory() as folder:
        for suffix in (".usda", ".usdc", ".usd"):
            f = Path(folder) / ("Example Model" + suffix)
            stage = Usd.Stage.CreateNew(f.as_posix())
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
            UsdGeom.SetStageMetersPerUnit(stage, 1.0)
            UsdGeom.Cube.Define(stage, "/Root/Box").GetSizeAttr().Set(3.5)
            stage.GetRootLayer().Save()
            del stage
            original = f.read_bytes()
            first = attach(f)
            second = attach(f)
            assert first != second
            for node in (first, second):
                assert not node.inputs() and not node.outputs()
                composed = node.stage()
                assert UsdGeom.Cube.Get(composed, "/Root/Box").GetSizeAttr().Get() == 3.5
                del composed
                node.destroy()
            assert f.read_bytes() == original
        invalid = Path(folder) / "bad.txt"
        invalid.touch()
        with pytest.raises(ValueError):
            attach(invalid)
        assert set(net.children()) == before
