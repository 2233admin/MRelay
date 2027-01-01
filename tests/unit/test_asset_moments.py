# SPDX-License-Identifier: GPL-3.0-only
import json
import urllib.error
import urllib.request

import numpy as np
import pytest

from mrelay.asset import live, moments, tries


def test_lanes_are_cut_where_a_part_changes():
    rows = [
        {"parts": {"head": "a"}},
        {"parts": {"head": "a", "hair": "x"}},
        {"parts": {"head": "b", "hair": "x"}},
    ]
    assert moments.lanes(rows) == {"head": [("a", 0, 1), ("b", 2, 2)], "hair": [("x", 1, 2)]}


def test_parts_of_two_moments_are_mixed():
    now, then = {"head": "b", "hair": "y"}, {"head": "a"}
    assert moments.mixed(now, then, ["head"]) == {"head": "a", "hair": "y"}
    assert moments.mixed(now, then, []) == {"head": "a"}  # there was no hair yet
    with pytest.raises(ValueError, match="没有 shoe"):
        moments.mixed(now, then, ["shoe"])


def test_moments_are_numbered_and_only_added(tmp_path):
    assert [moments.add(tmp_path, {"parts": {}, "note": n})["number"] for n in "ab"] == [1, 2]
    assert moments.find(moments.read(tmp_path), 2)["note"] == "b"
    with pytest.raises(ValueError, match="没有第 3 步"):
        moments.find(moments.read(tmp_path), 3)


def test_marks_hold_the_part_and_the_edges():
    top, wires = np.array([[-1, 0, 1, 1]]), np.array([[True, False, False, True]])
    assert moments.marked(np.array([0, 3]), top, wires).tolist() == [[0, 2, 8, 9]]


def history(home):
    """Two moments with pictures; the head is made in the second, a person liked its look, one check fails."""
    for n, step in ((1, "cover"), (2, "head")):
        file = f"{n:04d}_own.png"
        checks = {"EAR_CREASE": 9.0} if n == 2 else {}
        row = {"step": step, "note": "", "try": n, "checks": checks, "pictures": {"own": file}}
        moments.add(home, row | {"parts": {"head": f"v{n}"}})
        (home / moments.FOLDER / file).write_bytes(b"clay%d" % n)
    (home / moments.FOLDER / moments.marks_of("0002_own.png")).write_bytes(b"marks")
    tries.add(home, {"try": 2})
    tries.judge(home, 2, True, "就是这样")
    return home


def test_the_page_is_told_everything_but_private_things(tmp_path):
    told = moments.told(history(tmp_path), "doll", (4, 3))
    first, second = told["moments"]
    assert first["marks"] == {} and second["marks"] == {"0002_own.png": "0002_own_marks.png"}
    assert not first["near"]["own"] and second["near"]["own"]  # the camera goes near for the head
    assert second["said"] == {"good": True, "words": "就是这样"} and second["failed"] and not first["failed"]
    assert told["names"] == {"head": "头"} and str(tmp_path) not in json.dumps(told)


def test_the_saved_page_has_its_pictures_inside_and_asks_nobody(tmp_path):
    text = moments.page(history(tmp_path), "</script>", (4, 3))
    assert (
        "/*DATA*/" not in text and text.count("data:image/png;base64") == 3 and text.count("</script>") == 1
    )
    assert "http://" not in text and "https://" not in text


@pytest.fixture
def service(tmp_path):
    asked = []

    def back(number, parts):
        asked.append((number, parts))
        if number == 9:
            raise TimeoutError
        return True, "好"

    page = live.Playback(history(tmp_path), "doll", (4, 3), back)
    server, url = live.serve(page)

    def call(path, token=page.token, body=None, **headers):
        address = f"http://127.0.0.1:{server.port}{path}"
        headers |= {"Authorization": f"Bearer {token}"} if token else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(address, body, headers), timeout=5) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as error:
            return error.code, b""

    call.asked, call.url, call.server, call.home = asked, url, server, tmp_path
    yield call
    server.stop()


def test_the_live_page_gives_nothing_without_the_key(service):
    status, page = service("/", token=None)
    assert status == 200 and b"/*DATA*/null" in page and b"doll" not in page
    assert service.url.endswith("#" + service.server.gateway.token)
    for path in ("/history", "/picture/0001_own.png"):
        assert service(path, token=None)[0] == service(path, token="x")[0] == 401
    assert service("/back", token=None, body=b'{"number": 1}')[0] == 401
    assert service("/", Host="evil.example")[0] == 403
    assert service("/back", body=b'{"number": 1}', Origin="http://evil.example")[0] == 403
    assert service.asked == [] and not list(service.home.rglob("mcp.json"))


def test_the_live_page_follows_and_goes_back(service):
    told = json.loads(service("/history")[1])
    assert len(told["moments"]) == 2 and service("/history?" + told["stamp"])[0] == 204
    moments.add(service.home, {"step": "head", "parts": {}})
    assert len(json.loads(service("/history?" + told["stamp"])[1])["moments"]) == 3
    assert service("/picture/0001_own.png") == (200, b"clay1")
    for path in ("/picture/moments.jsonl", "/picture/..%2Fwalk.json", "/picture/../tries.jsonl", "/other"):
        assert service(path)[0] == 404
    origin = {"Origin": f"http://127.0.0.1:{service.server.port}"}
    assert json.loads(service("/back", body=b'{"number": 1, "parts": "head"}', **origin)[1])["ok"]
    assert not json.loads(service("/back", body=b'{"number": 9}')[1])["ok"]  # Blender is busy
    assert service.asked == [(1, "head"), (9, "")]
    for body in (b"x", b"[]", b'{"number": "1"}', b'{"number": true}', b'{"number": 1, "parts": 2}'):
        assert service("/back", body=body)[0] == 400
