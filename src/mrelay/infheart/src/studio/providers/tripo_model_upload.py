"""Shared signed upload for Tripo GLB inputs."""
from __future__ import annotations

import hashlib
from pathlib import Path
from tempfile import TemporaryFile
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from .....core.requests_gate import RequestException

from ..account.tripo_dcc.relay_errors import raise_for_tripo_error
from ..assets.paths import app_temp_dir
from ..core.exception import TranslatableExceptionMixin
from ..core.retexture_request import MAX_MODEL_BYTES
from ...logger import logger
from ...network import get_signed_session

if TYPE_CHECKING:
    from ..account.task_auth import TaskAuth


class TripoModelUploadError(TranslatableExceptionMixin, ValueError):
    """A user-facing GLB preparation or upload failure."""


def upload_glb(path: Path, digest: str, auth: TaskAuth, *,
               changed_message: str = "The model changed after the texture quote") -> str:
    # Upload exactly the approved bytes, even if the original changes during the PUT.
    scratch = app_temp_dir("tripo_model_upload")
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryFile(dir=scratch) as frozen, path.open("rb") as source:
        sha = hashlib.sha256()
        size = 0
        for block in iter(lambda: source.read(1024 * 1024), b""):
            size += len(block)
            if size > MAX_MODEL_BYTES:
                raise TripoModelUploadError("Choose a GLB model up to 150 MB")
            sha.update(block)
            frozen.write(block)
        if sha.hexdigest() != digest:
            raise TripoModelUploadError(changed_message)
        frozen.seek(0)
        if frozen.read(8) != b"glTF\x02\x00\x00\x00":
            raise TripoModelUploadError("The model is not a valid GLB")
        frozen.seek(0)
        endpoint = auth.endpoint_url.rsplit("/api/", 1)[0] + "/api/files/presign"
        stage = "upload ticket"
        try:
            with get_signed_session() as session:
                reply = session.post(endpoint, json={"format": "glb"}, headers=auth.endpoint.headers(),
                                     auth=auth.endpoint.auth, timeout=(10, 40), allow_redirects=False)
                body = reply.json()
                raise_for_tripo_error(reply.status_code, body, reply.headers.get("Retry-After"))
                data = body.get("data") or {}
                url, token = data.get("presigned_url"), data.get("file_token")
                if not isinstance(url, str) or urlsplit(url).scheme != "https" or not isinstance(token, str) or not token:
                    raise TripoModelUploadError("Tripo did not return a valid model upload ticket")
                stage = "storage PUT"
                # The storage PUT has no DCC headers, API key, or replay of a billable request.
                uploaded = session.put(url, data=frozen, headers={"Content-Type": "application/octet-stream"},
                                       timeout=(10, 120), allow_redirects=False)
                if not 200 <= uploaded.status_code < 300:
                    logger.warning("Tripo GLB upload failed at %s (HTTP %d)", stage, uploaded.status_code)
                    raise TripoModelUploadError("Could not upload the model. Try again.")
                return token
        except RequestException as error:
            # Requests exceptions may contain the full signed storage URL.
            logger.warning("Tripo GLB upload failed at %s (%s)", stage, type(error).__name__)
            raise TripoModelUploadError("Could not upload the model. Check your connection and try again.") from None
