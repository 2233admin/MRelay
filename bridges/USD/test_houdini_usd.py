# SPDX-License-Identifier: GPL-3.0-only
"""Run with hython in a fresh session. No HIP file is written."""
from pathlib import Path
import tempfile
import runpy
import hou
from pxr import Usd, UsdGeom

attach = runpy.run_path(str(Path(__file__).with_name("houdini_usd.py")))["attach"]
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
        for n in (first, second):
            assert not n.inputs() and not n.outputs()
            composed = n.stage()
            assert UsdGeom.Cube.Get(composed,"/Root/Box").GetSizeAttr().Get()==3.5
            del composed
            n.destroy()
        assert f.read_bytes()==original
        print("OK", suffix)
    invalid = Path(folder) / "bad.txt"
    invalid.touch()
    try:
        attach(invalid)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid file accepted")
    assert set(net.children()) == before
    print("USD SOLARIS PASS", hou.applicationVersionString())
