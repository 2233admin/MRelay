"""Application-level credentials Tripo issues to this add-on, per region and environment.

One set per (region, env): the HMAC secret signs requests, the AES key seals
the user's API key, ``kid`` names the AES key so Tripo can rotate it (two ids
coexist during a rotation). They are handed over out of band and read
from a file on this computer, never from the source; a missing entry means that region / environment cannot be used
yet and the Tripo login reports itself unavailable.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path

from ...config.service_profiles import service_profile


@dataclass(frozen=True)
class AppCredentials:
    app_id: str
    hmac_secret: str
    kid: str
    aes_key: bytes  # 32 bytes

    def __post_init__(self) -> None:
        if len(self.aes_key) != 32:
            raise ValueError("Tripo DCC aes_key must decode to 32 bytes")


def _from_base64(app_id: str, hmac_secret: str, kid: str, aes_key_b64: str) -> AppCredentials:
    return AppCredentials(app_id=app_id, hmac_secret=hmac_secret, kid=kid, aes_key=base64.b64decode(aes_key_b64))


# 由 Tripo 线下下发: CN staging (2026-09-22, 《DCC 接入国内测试密钥》), CN production
# (2026-09-23, 《DCC 接入凭据 (CN production)》); OV production
# (2026-10-29, 《Tripo DCC Partner API · 海外（OV）接入凭据》)。
# Not in the source: they were issued to one add-on, and this repository is public.
# {"<region>/<env>": {"app_id", "hmac_secret", "kid", "aes_key_b64"}}
_FILE = "MRELAY_TRIPO_APP"


def _load() -> dict[tuple[str, ...], AppCredentials]:
    """What this computer has been given; nothing where the file is missing or cannot be read."""
    try:
        path = Path(os.environ.get(_FILE) or Path.home() / ".mrelay" / "tripo_app.json")
        sets = json.loads(path.read_text(encoding="utf-8"))
        return {tuple(key.split("/")): _from_base64(**one) for key, one in sets.items()}
    except (OSError, RuntimeError, ValueError, TypeError, AttributeError):
        return {}


def app_credentials_for(region: str, env: str) -> AppCredentials | None:
    """This computer's credentials for ``(region, env)``; ``None`` when it has none."""
    try:
        profile = service_profile(region, env)
    except ValueError:
        return None
    return _load().get((profile.credential_region, env))


__all__ = ["AppCredentials", "app_credentials_for"]
