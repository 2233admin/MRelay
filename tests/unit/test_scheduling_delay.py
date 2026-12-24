import json
from datetime import UTC, datetime

from mrelay.scheduling import logic


def utc(*args) -> float:
    return datetime(*args, tzinfo=UTC).timestamp()


def write(root, rule, created, enabled=True, last=None):
    path = root / ".mrelay" / "schedules.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {"id": "a" * 32, "brief": "b", "rule": rule, "created_at": created, "last_fire": last}
    path.write_text(json.dumps({"enabled": enabled, "tasks": [row]}), encoding="utf-8")


def test_none_without_file_or_tasks_or_when_paused(tmp_path):
    assert logic.next_delay(tmp_path, now=0.0, zone="UTC") is None
    write(tmp_path, {"kind": "daily", "local_time": "10:05"}, 0.0, enabled=False)
    assert logic.next_delay(tmp_path, now=utc(2026, 12, 14, 10), zone="UTC") is None


def test_once_counts_down_to_the_local_time(tmp_path):
    write(tmp_path, {"kind": "once", "local_datetime": "2030-01-02T03:04"}, utc(2026, 1, 1))
    assert logic.next_delay(tmp_path, now=utc(2030, 1, 2, 3, 2, 20), zone="UTC") == 100.0


def test_interval_uses_its_anchor_grid(tmp_path):
    write(tmp_path, {"kind": "interval", "minutes": 10, "anchor_at": 1000.0}, 1000.0)
    assert logic.next_delay(tmp_path, now=1060.0, zone="UTC") == 540.0


def test_daily_before_and_after_the_time(tmp_path):
    write(tmp_path, {"kind": "daily", "local_time": "10:05"}, utc(2026, 12, 14, 9))
    assert logic.next_delay(tmp_path, now=utc(2026, 12, 14, 10), zone="UTC") == 300.0


def test_weekly_targets_the_weekday(tmp_path):
    # 2026-12-14 is a Monday; weekday 0 is Monday
    write(tmp_path, {"kind": "weekly", "weekdays": [0], "local_time": "10:05"}, utc(2026, 12, 14, 9))
    assert logic.next_delay(tmp_path, now=utc(2026, 12, 14, 10), zone="UTC") == 300.0


def test_capped_at_one_hour(tmp_path):
    write(tmp_path, {"kind": "once", "local_datetime": "2030-01-02T03:04"}, utc(2026, 1, 1))
    assert logic.next_delay(tmp_path, now=utc(2026, 1, 2), zone="UTC") == logic.MAX_DELAY


def test_overdue_is_floored_to_one_second(tmp_path):
    write(tmp_path, {"kind": "once", "local_datetime": "2026-01-02T03:04"}, utc(2026, 1, 1))
    assert logic.next_delay(tmp_path, now=utc(2026, 1, 3), zone="UTC") == logic.MIN_DELAY


def test_fired_once_task_has_no_delay(tmp_path):
    write(
        tmp_path,
        {"kind": "once", "local_datetime": "2030-01-02T03:04"},
        utc(2026, 1, 1),
        last=utc(2030, 1, 2, 3, 4),
    )
    assert logic.next_delay(tmp_path, now=utc(2030, 1, 2, 3, 5), zone="UTC") is None
