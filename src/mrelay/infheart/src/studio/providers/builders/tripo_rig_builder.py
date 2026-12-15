"""Build the paid Tripo rig request from the input and skeleton approved by the user."""
from __future__ import annotations

from .base import ProviderRequest, RequestBuilder, RequestData
from ...core.rig_request import RIG_MODEL, RIG_ROUTE


class TripoRigBuilder(RequestBuilder):
    def build(self, request: ProviderRequest) -> RequestData:
        auth = request.auth
        if auth.endpoint.auth is None or not auth.endpoint_url.endswith("/" + RIG_ROUTE):
            raise ValueError("Tripo rigging requires the signed DCC route")
        rig_type = request.params["rig_type"]
        payload = {"input": request.params["__approved_local_rig_input"], "model": RIG_MODEL,
                   "rig_type": rig_type, "out_format": "glb"}
        if rig_type == "biped":
            payload["spec"] = "tripo"
        return RequestData(
            url=auth.endpoint_url, headers=auth.endpoint.headers(), auth=auth.endpoint.auth,
            payload=payload,
            attach_request_id=False,
        )
