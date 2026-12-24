import json
from types import SimpleNamespace

import pytest

from mrelay.core import egress
from mrelay.core.ops import REGISTRY
from mrelay.notify import (
    logic,
    ops,
)


def test_validate_bounds_and_severity():
    fields = logic.validate("  标题  ", "正文" * 800, "warning", "s" * 200, "k" * 100)
    assert fields["title"] == "标题" and len(fields["body"]) <= logic.MAX_BODY
    assert len(fields["source"]) <= logic.MAX_SOURCE and len(fields["key"]) <= logic.MAX_KEY
    with pytest.raises(ValueError):
        logic.validate("", "", "info", "", "")
    with pytest.raises(ValueError):
        logic.validate("x", "", "critical", "", "")


def test_latest_is_newest_first_and_keyed_entries_replace_older_ones(tmp_path):
    path = logic.log_path(tmp_path)
    logic.append(path, logic.validate("第一", "", "info", "", "run"), 1.0)
    logic.append(path, logic.validate("第二", "", "success", "", ""), 2.0)
    logic.append(path, logic.validate("第三", "", "info", "", "run"), 3.0)
    titles = [row["title"] for row in logic.latest(path)]
    assert titles == ["第三", "第二"]


def test_log_is_bounded(tmp_path):
    path = logic.log_path(tmp_path)
    for index in range(logic.MAX_LINES + 20):
        logic.append(path, logic.validate(f"n{index}", "", "info", "", ""), float(index))
    assert len(path.read_text(encoding="utf-8").splitlines()) == logic.MAX_LINES


def test_clear_removes_the_log(tmp_path):
    path = logic.log_path(tmp_path)
    logic.append(path, logic.validate("x", "", "info", "", ""))
    assert logic.clear(path) == 1 and not path.exists()
    assert logic.clear(path) == 0


def test_webhook_body_carries_only_the_visible_fields():
    body = json.loads(
        logic.webhook_body(
            {"title": "t", "body": "b", "severity": "info", "source": "s", "time": 1.0, "key": "k", "id": "x"}
        )
    )
    assert set(body) == {"title", "body", "severity", "source", "time"}


def _host(tmp_path, *, url="", standing=frozenset()):
    return SimpleNamespace(
        project_root=lambda: tmp_path,
        webhook_url=lambda: url,
        egress_policy=lambda: egress.Policy(
            remote_hosts=frozenset({"hooks.example.com"}),
            online_access=lambda: True,
            standing=standing,
            log_path=tmp_path / "egress.jsonl",
        ),
    )


def _send(host, **overrides):
    values = {
        "title": "定时错过",
        "body": "",
        "severity": "warning",
        "source": "",
        "key": "",
        "forward": True,
    }
    values.update(overrides)
    return REGISTRY.get("notify.send").run(host, values)


def test_send_records_locally_and_reports_no_webhook_when_unset(tmp_path):
    result = _send(_host(tmp_path))
    assert result.ok and result.outputs["webhook"] == "未配置 Webhook"
    assert logic.latest(logic.log_path(tmp_path))[0]["title"] == "定时错过"


def test_webhook_needs_the_standing_permission(tmp_path):
    host = _host(tmp_path, url="https://hooks.example.com/in")
    result = _send(host)
    assert result.ok and "长期许可" in result.outputs["webhook"]


def test_webhook_sends_only_the_notification_body(tmp_path, monkeypatch):
    sent = {}

    def fake_request(policy, method, url, *, feature, body, headers, timeout, max_bytes):
        sent.update(method=method, url=url, feature=feature, body=body, headers=headers)
        return egress.Response(204, {}, b"")

    monkeypatch.setattr(ops.egress, "request", fake_request)
    host = _host(
        tmp_path,
        url="https://hooks.example.com/in",
        standing=frozenset({("hooks.example.com", "notify.webhook")}),
    )
    result = _send(host, body="一切正常", key="k1")
    assert result.outputs["webhook"] == "已发送"
    assert sent["method"] == "POST" and sent["feature"] == "notify.webhook"
    assert json.loads(sent["body"])["body"] == "一切正常"
    assert b"k1" not in sent["body"] and "Authorization" not in sent["headers"]


def test_forward_false_never_contacts_the_webhook(tmp_path, monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("no request expected")

    monkeypatch.setattr(ops.egress, "request", boom)
    host = _host(
        tmp_path,
        url="https://hooks.example.com/in",
        standing=frozenset({("hooks.example.com", "notify.webhook")}),
    )
    assert _send(host, forward=False).outputs.get("webhook") is None


def test_clear_op_is_human_only_and_removes_entries(tmp_path):
    op = REGISTRY.get("notify.clear")
    assert not op.agent
    _send(_host(tmp_path), forward=False)
    assert op.run(_host(tmp_path), {}).outputs["cleared"] == 1


def test_send_is_agent_visible_as_writes_files():
    op = REGISTRY.get("notify.send")
    assert op.agent and op.effect == "writes_files"
