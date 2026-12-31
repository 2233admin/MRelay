# SPDX-License-Identifier: GPL-3.0-only
"""The programs that run a model beside Blender: which device they take, and what they do when it fails."""

import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mrelay.core import procenv

HERE = Path(procenv.__file__).parents[1] / "vision"
CPU, CARD = "CPUExecutionProvider", "DmlExecutionProvider"


@pytest.fixture
def workers(monkeypatch):
    """The two programs as they run, side by side in a folder, and an onnxruntime that only plays along."""
    monkeypatch.syspath_prepend(str(HERE))
    told = SimpleNamespace(asked=[], broken={}, says=lambda x: x[:, :1])

    class Session:
        def __init__(self, model, options, providers):
            told.asked.append((providers[0], options.__dict__.get("enable_mem_pattern", True)))
            if told.broken.get(providers[0]) == "load":
                raise RuntimeError("no room on the card")
            self.on = providers[0]

        def get_providers(self):
            return [self.on]

        def get_inputs(self):
            return [SimpleNamespace(name="in")]

        def run(self, _, given):
            if told.broken.get(self.on) == "run":
                raise RuntimeError("the card went away")
            out = told.says(given["in"])
            return [out * np.nan if told.broken.get(self.on) == "none" else out]

    fake = SimpleNamespace(
        SessionOptions=SimpleNamespace,
        InferenceSession=Session,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL=0),
        GraphOptimizationLevel=SimpleNamespace(ORT_ENABLE_EXTENDED=2),
        get_available_providers=lambda: [CARD, CPU],
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    for name in ("depth_worker", "cut_worker", "normal_worker"):
        monkeypatch.delitem(sys.modules, name, raising=False)
        setattr(told, name, importlib.import_module(name))
        monkeypatch.delitem(sys.modules, name)
    return told


def go(workers, tmp_path, picture):
    np.savez(tmp_path / "in.npz", a=picture)
    workers.depth_worker.work(workers.cut_worker.cut, "m", tmp_path / "in.npz", tmp_path / "out.npz")
    with np.load(tmp_path / "out.npz") as out:
        return out["a"]


@pytest.mark.parametrize("broken", [None, "load", "run", "none"])
def test_the_card_is_taken_and_the_processor_when_it_fails(workers, tmp_path, broken):
    workers.broken = {CARD: broken}
    out = go(workers, tmp_path, np.zeros((30, 40, 3), np.float32))
    assert out.shape == (30, 40) and np.isfinite(out).all()
    assert workers.asked == [(CARD, False)] + ([(CPU, True)] if broken else [])
    workers.broken = {CARD: broken or "load", CPU: "run"}
    with pytest.raises(RuntimeError, match="went away"):
        go(workers, tmp_path, np.zeros((30, 40, 3), np.float32))


def test_what_the_model_says_comes_back_in_the_size_of_the_picture(workers, tmp_path):
    seen = []

    def says(x):
        seen.append(x.shape)
        return np.where(x[:, :1] > 0, 20.0, -20.0)  # what is bright is the thing

    workers.says = says
    picture = np.zeros((300, 520, 3), np.float32)
    picture[60:200, 100:400] = 1
    out = go(workers, tmp_path, picture)
    assert seen == [(1, 3, 1024, 1024)]
    assert ((out > 0.5) == (picture[..., 0] > 0)).mean() > 0.995


def test_normals_keep_the_shape_of_the_picture_and_come_back_right_way_round(workers):
    """The model that plays along says for every place its colour; it is fed blue first."""

    def run(_, given):
        return [next(iter(given.values()))]

    session = SimpleNamespace(run=run, get_inputs=lambda: [SimpleNamespace(name="in")])
    for shape in ((70, 40), (900, 600)):  # seen once, and seen again from near
        rgb = np.ones((*shape, 3)) * [0.2, 0.4, 0.8]
        rgb[: shape[0] // 2] = [0.8, 0.4, 0.2]
        out = workers.normal_worker.face(session, rgb)
        assert out.shape == rgb.shape and np.allclose(np.linalg.norm(out, axis=2), 1)
        for row, told in ((shape[0] // 5, [0.2, 0.4, 0.8]), (shape[0] * 4 // 5, [0.8, 0.4, 0.2])):
            assert np.allclose(out[row, shape[1] // 2], np.array(told) / np.linalg.norm(told), atol=1e-3)
