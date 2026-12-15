from mrelay.automation import actions


def test_switch_defaults_are_harmless_and_local():
    defaults = {a.key: a.default for a in actions.ACTIONS}
    assert defaults == {"auto_notify_missed": True, "auto_acp_check": False}


def test_all_off_returns_nothing():
    missed = [{"id": "a", "brief": "晨报", "count": 2}]
    rows = [{"name": "Codex", "installed": True}]
    assert actions.notices_on_open({}, missed, rows) == []


def test_missed_notice_is_keyed_per_task_and_bounded():
    missed = [{"id": "a", "brief": "晨报" * 80, "count": 3}]
    (notice,) = actions.notices_on_open({"auto_notify_missed": True}, missed, None)
    assert notice["key"] == "missed:a" and notice["severity"] == "warning"
    assert "3 次" in notice["body"] and notice["source"] == "scheduling"


def test_acp_check_only_lists_installed_agents_and_needs_its_switch():
    rows = [{"name": "Codex", "installed": True}, {"name": "OpenCode", "installed": False}]
    (notice,) = actions.notices_on_open({"auto_acp_check": True}, [], rows)
    assert "Codex" in notice["body"] and "OpenCode" not in notice["body"]
    assert actions.notices_on_open({"auto_acp_check": True}, [], None) == []
    (empty,) = actions.notices_on_open({"auto_acp_check": True}, [], [{"name": "X", "installed": False}])
    assert empty["body"].endswith("无")
