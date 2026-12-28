import sys
from pathlib import Path

import pytest

from mrelay.agent import acp_ops, acp_options, acp_profiles
from mrelay.core import procenv

FAKE_AGENT = """
import json, sys
for line in sys.stdin:
    message = json.loads(line)
    if "id" not in message:
        continue
    method = message.get("method")
    if method == "initialize":
        result = {"protocolVersion": 1, "agentCapabilities": {}}
    elif method == "session/new":
        result = {
            "sessionId": "s1",
            "configOptions": [{
                "id": "model", "type": "select", "name": "Model", "currentValue": "m1",
                "options": [{"value": "m1", "name": "Model One"}, {"value": "m2", "name": "Model Two"}],
            }],
        }
    else:
        result = {}
    print(json.dumps({"jsonrpc": "2.0", "id": message["id"], "result": result}), flush=True)
"""


def test_presets_are_the_six_listed_agents_with_unique_keys():
    keys = [p.key for p in acp_profiles.PRESETS]
    assert keys == ["codex", "claude", "opencode", "antigravity", "dsh", "workbuddy"]
    assert len(set(keys)) == len(keys)
    assert acp_profiles.by_key("codex").command == "npx"
    with pytest.raises(ValueError):
        acp_profiles.by_key("nope")


def test_user_config_replaces_or_adds_and_skips_malformed():
    found = {
        p.key: p
        for p in acp_profiles.from_config(
            {
                "opencode": {"name": "OC", "command": "oc2", "args": ["acp"]},
                "mine": {"command": "tool", "args": ["--x"]},
                "bad": {"command": 3},
                "worse": {"command": "t", "args": [1]},
                "": {"command": "x"},
            }
        )
    }
    assert found["opencode"].command == "oc2" and found["opencode"].name == "OC"
    assert found["mine"].args == ("--x",)
    assert "bad" not in found and "worse" not in found and "" not in found


def test_status_reports_missing_unregistered_and_registered(tmp_path):
    preset = acp_profiles.by_key("opencode")
    empty = tmp_path / "empty"
    empty.mkdir()
    assert acp_profiles.status(preset, frozenset(), search_path=str(empty))["installed"] is False

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    program = bin_dir / ("opencode.exe" if sys.platform == "win32" else "opencode")
    program.write_text("#!/bin/sh\n", encoding="utf-8")
    program.chmod(0o755)
    row = acp_profiles.status(preset, frozenset(), search_path=str(bin_dir))
    assert row["installed"] and not row["registered"]
    row = acp_profiles.status(preset, frozenset({program.resolve()}), search_path=str(bin_dir))
    assert row["registered"] and "未检查" in row["reason"]


def test_select_options_reads_config_options_and_legacy_models():
    response = {
        "configOptions": [
            {
                "id": "model",
                "type": "select",
                "name": "Model",
                "currentValue": "m1",
                "options": [{"value": "m1", "name": "One"}, {"value": "m2"}],
            },
            {"id": "x", "type": "text"},
        ]
    }
    options = acp_options.select_options(response)
    assert [o.category for o in options] == ["model"]
    assert options[0].label("m2") == "m2" and options[0].label("m1") == "One"
    legacy = acp_options.select_options(
        {"models": {"currentModelId": "a", "availableModels": [{"modelId": "a", "name": "A"}]}}
    )
    assert legacy[0].legacy_model and legacy[0].choices == (("a", "A"),)


def test_probe_starts_registered_agent_and_reads_its_options(tmp_path):
    script = tmp_path / "agent.py"
    script.write_text(FAKE_AGENT, encoding="utf-8")
    python = Path(sys.executable).resolve()
    policy = procenv.Policy(programs=frozenset({python}), log_path=tmp_path / "procs.jsonl")
    options = acp_ops.probe_agent(policy, str(python), [str(script)], tmp_path)
    assert options[0]["id"] == "model" and options[0]["current"] == "m1"
    assert [c["value"] for c in options[0]["choices"]] == ["m1", "m2"]


def test_probe_refuses_unregistered_program(tmp_path):
    script = tmp_path / "agent.py"
    script.write_text(FAKE_AGENT, encoding="utf-8")
    policy = procenv.Policy(programs=frozenset(), log_path=tmp_path / "procs.jsonl")
    with pytest.raises(procenv.ProcessDenied):
        acp_ops.probe_agent(policy, sys.executable, [str(script)], tmp_path)


def test_ops_are_registered_with_their_safety_flags():
    from mrelay.core.ops import REGISTRY

    presets = REGISTRY.get("acp.presets")
    probe = REGISTRY.get("acp.probe")
    assert presets.agent and presets.effect == "readonly"
    assert not probe.agent and probe.effect == "readonly"
    assert probe.params[0].choices == tuple(p.key for p in acp_profiles.PRESETS)
