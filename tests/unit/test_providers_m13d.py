import json
from types import SimpleNamespace

import pytest

from mrelay.core import egress
from mrelay.core.ops import REGISTRY
from mrelay.generation import capabilities as cap
from mrelay.generation import llm, ops  # noqa: F401  registers operations

KEY = "sk-SECRET-KEY-M13D-ONLY-IN-HEADER"
BASE = "https://api.example.com/v1"


class _Resp:
    status = 200

    def __init__(self, data):
        self._data = [data, b""]

    def read(self, n):
        return self._data.pop(0)

    def getheaders(self):
        return []


def _conn(sent, payload, status=200):
    class Conn:
        def request(self, method, path, body, headers):
            sent.append((method, path, headers))

        def getresponse(self):
            response = _Resp(json.dumps(payload).encode())
            response.status = status
            return response

        def close(self):
            pass

    return lambda target, timeout: Conn()


def _policy(tmp_path, standing=frozenset({("api.example.com", "llm.chat")})):
    return egress.Policy(
        remote_hosts=frozenset({"api.example.com"}),
        online_access=lambda: True,
        standing=standing,
        log_path=tmp_path / "egress.jsonl",
    )


# Token and vision matching ---------------------------------------------------


@pytest.mark.parametrize(
    "model_id, context",
    [
        ("gpt-5.6-sol", 1_050_000),
        ("openai/gpt-5.6-sol:free", 1_050_000),
        ("claude-sonnet-4-6-2026-01-01", 1_000_000),
        ("claude-haiku-4-5", 200_000),
        ("claude-haiku-4-5-variant-x", 0),
        ("some-unknown-model", 0),
    ],
)
def test_token_capability_keeps_known_base_and_drops_unknown(model_id, context):
    assert cap.infer_token_capability(model_id).context_window == context


@pytest.mark.parametrize(
    "model_id, vision",
    [
        ("gpt-4o", True),
        ("gpt-5.4", True),
        ("gpt-5.3-codex-spark", False),
        ("deepseek-v4-flash", True),
        ("deepseek-v4-pro", False),
        ("text-embedding-3-large", False),
        ("gpt-4o-transcribe", False),
        ("claude-sonnet-4-6", True),
    ],
)
def test_vision_is_inferred_only_for_known_families(model_id, vision):
    assert cap.infer_supports_vision(model_id) is vision


# Reasoning profiles -----------------------------------------------------------


@pytest.mark.parametrize(
    "model_id, preset",
    [
        ("gpt-6", "openai_gpt_6"),
        ("gpt-5.6-sol", "openai_gpt_5_6"),
        ("gpt-5.7-future", "openai_default"),
        ("gpt-5", "openai_gpt_5"),
        ("o3-mini", "openai_o"),
        ("claude-opus-4-6", "claude_opus"),
        ("deepseek-v4-pro", "deepseek_v4"),
        ("qwen3-thinking", "always_on"),
        ("unknown-model", "none"),
    ],
)
def test_reasoning_preset_matches_model_family(model_id, preset):
    assert cap.infer_reasoning_capability(model_id).key == preset


def test_reasoning_override_and_unknown_override_falls_back_to_auto():
    assert cap.resolve_reasoning_capability("gpt-5", "claude_legacy").key == "claude_legacy"
    assert cap.resolve_reasoning_capability("gpt-5", "no-such-preset").key == "openai_gpt_5"
    assert cap.resolve_reasoning_capability("gpt-5", "").key == "openai_gpt_5"


def test_every_reasoning_level_is_a_string_and_levels_are_unique():
    for capability in cap._REASONING_CAPABILITIES.values():
        assert all(isinstance(level, str) for level in capability.levels)
        assert len(capability.levels) == len(set(capability.levels)), capability.key


def test_capability_of_packs_plain_data():
    info = cap.capability_of("gpt-4o")
    assert info["vision"] is True
    assert set(info) >= {"context_window", "max_output_tokens", "reasoning_levels", "reasoning_preset"}
    assert isinstance(info["reasoning_levels"], list)


# Catalogue parsing --------------------------------------------------------------


def test_catalog_keeps_smallest_declared_limit_and_sorts():
    rows = cap.parse_catalog(
        {
            "data": [
                {"id": "beta", "context_length": 8000, "top_provider": {"context_length": 4000}},
                {"id": "Alpha", "context_window": 128000},
                {"id": "alpha"},
                {"id": "  "},
                "not-a-dict",
            ]
        }
    )
    assert [row["id"] for row in rows] == ["Alpha", "alpha", "beta"]
    beta = next(row for row in rows if row["id"] == "beta")
    assert beta["context_window"] == 4000


def test_catalog_rejects_bad_shapes():
    with pytest.raises(ValueError):
        cap.parse_catalog({"nope": []})
    with pytest.raises(ValueError):
        cap.parse_catalog({"data": [{"id": ""}]})


# Remote calls through egress --------------------------------------------------------


def test_remote_models_is_get_with_bearer_and_no_key_in_log(tmp_path):
    sent = []
    payload = {"data": [{"id": "gpt-4o", "context_window": 128000}]}
    rows = llm.remote_models(_policy(tmp_path), BASE, KEY, connect=_conn(sent, payload))
    assert rows == [{"id": "gpt-4o", "context_window": 128000}]
    method, path, headers = sent[0]
    assert method == "GET" and path == "/v1/models"
    assert headers["Authorization"] == "Bearer " + KEY
    assert KEY not in (tmp_path / "egress.jsonl").read_text(encoding="utf-8")


def test_remote_models_refuses_host_outside_allowlist(tmp_path):
    policy = egress.Policy(
        remote_hosts=frozenset(), online_access=lambda: True, log_path=tmp_path / "e.jsonl"
    )
    with pytest.raises(egress.EgressDenied):
        llm.remote_models(policy, BASE, KEY, connect=_conn([], {"data": []}))


def test_remote_models_reports_status_and_bad_json(tmp_path):
    with pytest.raises(llm.ServiceError, match="HTTP 401"):
        llm.remote_models(_policy(tmp_path), BASE, KEY, connect=_conn([], {}, status=401))


def test_remote_models_rejects_bad_key_before_any_request(tmp_path):
    with pytest.raises(llm.ServiceError, match="环境变量"):
        llm.remote_models(_policy(tmp_path), BASE, "  bad\nkey  ", connect=_conn([], {}))


# Operations ----------------------------------------------------------------------------


def _host(tmp_path, *, standing, url=BASE, env="MRELAY_M13D_TEST_KEY"):
    return SimpleNamespace(
        egress_policy=lambda: _policy(tmp_path, standing=standing),
        llm_remote_url=lambda: url,
        llm_remote_key_env=lambda: env,
    )


def test_model_info_op_is_agent_readonly_and_applies_declared_limits():
    op = REGISTRY.get("generation.model_info")
    assert op.agent and op.effect == "readonly"
    result = op.run(None, {"model": "gpt-5.6-sol", "preset": "auto", "declared": '{"context_window": 2000}'})
    assert result.ok
    assert result.outputs["capability"]["context_window"] == 2000
    assert result.outputs["capability"]["max_output_tokens"] == 128_000


def test_model_info_op_rejects_non_object_declared():
    with pytest.raises(ValueError):
        REGISTRY.get("generation.model_info").run(None, {"model": "x", "preset": "auto", "declared": "[1]"})


def test_connection_test_is_human_only_readonly_and_needs_standing(tmp_path, monkeypatch):
    op = REGISTRY.get("generation.test_connection")
    assert not op.agent and op.effect == "readonly"
    monkeypatch.setenv("MRELAY_M13D_TEST_KEY", KEY)
    host = _host(tmp_path, standing=frozenset())
    with pytest.raises(ValueError, match="长期许可"):
        op.run(host, {"model": ""})


def test_connection_test_reports_models_without_key(tmp_path, monkeypatch):
    monkeypatch.setenv("MRELAY_M13D_TEST_KEY", KEY)
    host = _host(tmp_path, standing=frozenset({("api.example.com", "llm.chat")}))
    catalogue = cap.parse_catalog({"data": [{"id": "gpt-4o"}, {"id": "gpt-5"}]})
    monkeypatch.setattr(llm, "remote_models", lambda policy, url, key, **kw: catalogue)
    result = REGISTRY.get("generation.test_connection").run(host, {"model": "gpt-5"})
    assert result.ok and result.outputs["count"] == 2
    assert result.outputs["capability"]["reasoning_preset"] == "openai_gpt_5"
    assert KEY not in json.dumps(result.outputs) and KEY not in result.message


def test_connection_test_needs_the_env_var_set(tmp_path, monkeypatch):
    monkeypatch.delenv("MRELAY_M13D_MISSING", raising=False)
    host = _host(tmp_path, standing=frozenset({("api.example.com", "llm.chat")}), env="MRELAY_M13D_MISSING")
    with pytest.raises(ValueError, match="MRELAY_M13D_MISSING"):
        REGISTRY.get("generation.test_connection").run(host, {"model": ""})
