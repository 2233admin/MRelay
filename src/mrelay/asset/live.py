# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The playback page of one figure on this computer: its history is read from the files at every request, and going
back is handed to Blender. The address ends in the key of this session; without it nothing but the empty page is
given out. It comes and goes by the same door as the MCP service."""

from __future__ import annotations

import json
import re

from ..core.ingress import Door, Ingress, Reply
from . import loop, moments

HEADERS = (
    ("Cache-Control", "no-store"),
    ("Referrer-Policy", "no-referrer"),
    ("X-Content-Type-Options", "nosniff"),
    ("X-Frame-Options", "DENY"),
)
PICTURE = re.compile(r"/picture/(\w+\.png)")


def _reply(status, kind="text/plain; charset=utf-8", body=b""):
    return Reply(status, body, (("Content-Type", kind), *HEADERS))


def _json(payload, status=200):
    return _reply(status, "application/json", json.dumps(payload, ensure_ascii=False).encode())


class Playback(Door):
    """`back(number, parts)` goes back in Blender and answers (did it, what it says)."""

    def __init__(self, home, name, pane, back):
        super().__init__()
        self.home, self.name, self.pane, self.back = home, name, pane, back

    def arm(self, token, port):
        super().arm(token, port)
        self.origins = frozenset(f"http://{host}" for host in self.hosts)

    def handle(self, method, path, headers, read_body):
        head = {str(k).lower(): str(v) for k, v in headers.items()}
        path, _, mark = path.partition("?")
        if refused := self.local(head):
            return refused
        if (method, path) == ("GET", "/"):
            return _reply(200, "text/html; charset=utf-8", moments.PAGE.read_bytes())
        if refused := self.known(head):
            return refused
        if (method, path) == ("GET", "/history"):
            stamp = moments.stamp(self.home)
            if mark == stamp:
                return _reply(204)
            return _json({"stamp": stamp, **moments.told(self.home, self.name, self.pane)})
        if method == "GET" and (found := PICTURE.fullmatch(path)):
            file = self.home / moments.FOLDER / found[1]
            return _reply(200, "image/png", file.read_bytes()) if file.is_file() else _reply(404)
        if (method, path) == ("POST", "/say"):
            return self._say(self.body(head, read_body))
        if (method, path) == ("POST", "/back"):
            return self._back(self.body(head, read_body))
        return _reply(404)

    def _say(self, body):
        """A note for who works on the figure; it is written down, nothing in Blender is touched."""
        if isinstance(body, Reply):
            return body
        try:
            loop.say(self.home, json.loads(body)["words"])
        except (ValueError, KeyError, TypeError, AttributeError):
            return _reply(400)
        return _json({"ok": True})

    def _back(self, body):
        if isinstance(body, Reply):
            return body
        try:
            asked = json.loads(body)
            number, parts = asked["number"], asked.get("parts", "")
            if type(number) is not int or type(parts) is not str:
                raise TypeError
        except (ValueError, KeyError, TypeError, AttributeError):
            return _reply(400)
        try:
            ok, said = self.back(number, parts)
        except TimeoutError:
            ok, said = False, "Blender 正忙，已经排上队，忙完会自己退"
        return _json({"ok": ok, "message": said})


def serve(playback):
    """Starts serving on a free port; (the service to stop, the address to open)."""
    service = Ingress(playback, name="mrelay-playback", path="/", described=False)
    return service, f"{service.start()}#{playback.token}"
