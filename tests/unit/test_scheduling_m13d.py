import json
from datetime import datetime

import pytest

from mrelay.scheduling import logic
from mrelay.scheduling.timezone import resolve_tzinfo


def _write(root, tasks, enabled=True):
    path = root / ".mrelay" / "schedules.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"enabled": enabled, "tasks": tasks}), encoding="utf-8")


def _ts(*args, zone="UTC"):
    return datetime(*args, tzinfo=resolve_tzinfo(zone)).timestamp()


def _daily(ident, created, zone="UTC", at="09:00", last=None):
    return {
        "id": ident,
        "brief": ident,
        "rule": {"kind": "daily", "local_time": at},
        "zone": zone,
        "created_at": created,
        "last_fire": last,
    }


def test_missed_daily_occurrences_are_skipped_and_recorded_not_drafted(tmp_path):
    _write(tmp_path, [_daily("a", _ts(2026, 12, 10, 8, 0))])
    now = _ts(2026, 12, 13, 12, 0)
    skipped = logic.skip_missed(tmp_path, now)
    # 12-10, 12-11, 12-12 and 12-13 at 09:00 UTC all passed while Blender was closed.
    assert skipped == [{"id": "a", "brief": "a", "count": 4, "missed_at": _ts(2026, 12, 10, 9, 0)}]
    row = logic.tasks(tmp_path)[0]
    assert row["last_status"] == "missed" and row["missed_count"] == 4
    assert logic.due_now(tmp_path, now) == []


def test_skip_is_idempotent_on_next_open(tmp_path):
    _write(tmp_path, [_daily("a", _ts(2026, 12, 10, 8, 0))])
    now = _ts(2026, 12, 13, 12, 0)
    logic.skip_missed(tmp_path, now)
    assert logic.skip_missed(tmp_path, now + 60) == []


def test_occurrence_not_yet_due_is_left_alone(tmp_path):
    _write(tmp_path, [_daily("a", _ts(2026, 12, 13, 8, 0))])
    assert logic.skip_missed(tmp_path, _ts(2026, 12, 13, 8, 30)) == []
    assert logic.tasks(tmp_path)[0].get("last_status", "never") == "never"


def test_paused_scheduler_skips_nothing(tmp_path):
    _write(tmp_path, [_daily("a", _ts(2026, 12, 10, 8, 0))], enabled=False)
    assert logic.skip_missed(tmp_path, _ts(2026, 12, 13, 12, 0)) == []


def test_each_task_keeps_its_own_zone_regardless_of_the_machine(tmp_path):
    # 09:00 Tokyo is 00:00 UTC. Last fired 12-12 00:00 UTC, so the next is 12-13 00:00 UTC, not 09:00 UTC.
    last = _ts(2026, 12, 12, 0, 0)
    _write(
        tmp_path, [_daily("tokyo", _ts(2026, 12, 10, 8, 0, zone="Asia/Tokyo"), zone="Asia/Tokyo", last=last)]
    )
    rows = logic.tasks(tmp_path)
    assert logic.due(rows, _ts(2026, 12, 12, 23, 0), zone="UTC") == []
    assert logic.due(rows, _ts(2026, 12, 13, 0, 30), zone="UTC") == ["tokyo"]
    assert logic.list_schedules(tmp_path, _ts(2026, 12, 12, 23, 0))[0]["zone"] == "Asia/Tokyo"


def test_claim_then_record_writes_status_before_the_side_effect(tmp_path):
    _write(tmp_path, [_daily("a", _ts(2026, 12, 10, 8, 0))])
    logic.claim(tmp_path, "a", 111.0)
    row = logic.tasks(tmp_path)[0]
    assert row["last_status"] == "claimed" and row["last_fire"] == 111.0
    logic.record(tmp_path, "a", False)
    assert logic.tasks(tmp_path)[0]["last_status"] == "failed"
    logic.record(tmp_path, "a", True)
    assert logic.tasks(tmp_path)[0]["last_status"] == "drafted"


def test_add_stores_a_validated_zone_and_rejects_bad_ones(tmp_path):
    rule = logic.rule_from("daily", "09:00", 1, "", 0, 0.0)
    ident = logic.add(tmp_path, "晨报", rule, "Asia/Tokyo")
    assert logic.tasks(tmp_path)[0]["zone"] == "Asia/Tokyo" and ident
    with pytest.raises(ValueError):
        logic.add(tmp_path, "坏", rule, "Mars/Olympus")


def test_list_rows_expose_status_zone_and_missed(tmp_path):
    _write(tmp_path, [_daily("a", _ts(2026, 12, 10, 8, 0))])
    logic.skip_missed(tmp_path, _ts(2026, 12, 11, 12, 0))
    (row,) = logic.list_schedules(tmp_path, _ts(2026, 12, 11, 12, 0))
    assert row["status"] == "missed" and row["zone"] == "UTC" and row["missed"] == 2
