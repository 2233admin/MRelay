"""Prepare and check a Tripo rig input on a worker, before any paid request."""
from __future__ import annotations

from pathlib import Path
from threading import Event
from time import monotonic
from typing import TYPE_CHECKING
from uuid import UUID

from .....core.requests_gate import RequestException

from .tripo_model_upload import upload_glb
from ..account.tripo_dcc.relay_errors import raise_for_tripo_error
from ..core.exception import StudioException, TranslatableParameterValidationException
from ..core.retexture_request import glb_digest
from ..core.rig_request import PreparedRig, RIG_ROUTE, RIG_TYPES
from ...network import get_signed_session

if TYPE_CHECKING:
    from .....core.requests_gate import Response

    from ..account.task_auth import TaskAuth

_CHECK_TIMEOUT = 180.0
_POLL_INTERVAL = 2.0
_REQUEST_TIMEOUT = (10, 30)


def _task_data(response: Response) -> dict:
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Tripo returned an invalid rig check result")
    raise_for_tripo_error(response.status_code, data, response.headers.get("Retry-After"))
    task = data.get("data")
    if not isinstance(task, dict):
        raise ValueError("Tripo returned an invalid rig check result")
    return task


def prepare_rig(auth: TaskAuth, source_task: str, path: Path | None, cancelled: Event) -> PreparedRig | None:
    """Upload at most once, then poll the free check and retain exactly its input."""
    if auth.endpoint.auth is None or not auth.endpoint_url.endswith("/" + RIG_ROUTE):
        raise ValueError("Tripo rigging requires the signed DCC route")
    if cancelled.is_set():
        return None
    if source_task:
        UUID(source_task)
        source = source_task
    elif path is not None:
        try:
            digest = glb_digest(path, for_upload=True)
        except ValueError as error:
            # GLB validation raises a known message for a bad file or size.
            raise TranslatableParameterValidationException(str(error)) from None
        source = upload_glb(path, digest, auth, changed_message="The model changed before the rig check")
    else:
        raise TranslatableParameterValidationException("Choose a GLB model or a Tripo generation result")
    if cancelled.is_set():
        return None

    try:
        recommendation, notice = _check_rig(auth, source, cancelled)
    except (RequestException, StudioException, ValueError):
        recommendation, notice = "", "The Tripo rig check failed. Choose a skeleton to continue."
    if cancelled.is_set():
        return None
    return PreparedRig(source, source_task, recommendation, notice)


def _check_rig(auth: TaskAuth, source: str, cancelled: Event) -> tuple[str, str]:
    relay = auth.endpoint_url.removesuffix(RIG_ROUTE)
    headers = auth.endpoint.headers()
    with get_signed_session() as session:
        task = _task_data(session.post(relay + "animations/rig-check", json={"input": source},
                                       headers=headers, auth=auth.endpoint.auth, timeout=_REQUEST_TIMEOUT,
                                       allow_redirects=False))
        task_id = str(UUID(str(task.get("task_id") or "")))
        deadline = monotonic() + _CHECK_TIMEOUT
        while monotonic() < deadline:
            if cancelled.wait(_POLL_INTERVAL):
                return "", ""
            state = _task_data(session.get(relay + "tasks/" + task_id, headers=headers,
                                           auth=auth.endpoint.auth, timeout=_REQUEST_TIMEOUT, allow_redirects=False))
            status = state.get("status")
            if status == "success":
                result = state.get("output")
                if not isinstance(result, dict) or not isinstance(result.get("riggable"), bool):
                    raise ValueError("Tripo returned an invalid rig check result")
                rig_type = result.get("rig_type") or result.get("topology")
                recommendation = rig_type if isinstance(rig_type, str) and rig_type in RIG_TYPES else ""
                if not result["riggable"]:
                    return recommendation, "Tripo could not confirm this model can be rigged. You can still choose a skeleton."
                if not recommendation:
                    return "", "Tripo did not recommend a skeleton. Choose one to continue."
                return recommendation, ""
            if status in {"failed", "cancelled", "banned", "expired"}:
                return "", "The Tripo rig check failed. Choose a skeleton to continue."
    return "", "The Tripo rig check timed out. Choose a skeleton to continue."
