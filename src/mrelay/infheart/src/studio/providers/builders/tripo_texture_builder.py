"""Submit one retexture through the DCC relay. Status and files belong to DCC history."""
from __future__ import annotations

from pathlib import Path

from ......core.requests_gate import RequestException

from .base import ProviderRequest, RequestBuilder, RequestData
from .tripo_v3_image_builder import upload_tripo_references
from ..oss_uploader import OssUploader
from ..tripo_model_upload import upload_glb as _upload_model
from ...core.local_assets import staged_approved_image_paths
from ...core.retexture_request import (DEFAULT_TEXTURE_ALIGNMENT, DEFAULT_TEXTURE_QUALITY,
                                       TEXTURE_VERSION, TEXTURE_VIEWS, TextureGuidance,
                                       validate_texture_alignment, validate_texture_quality)


class TripoTextureBuilder(RequestBuilder):
    def build(self, request: ProviderRequest) -> RequestData:
        auth = request.auth
        if auth.endpoint.auth is None or not auth.endpoint_url.endswith("/models/texture"):
            raise ValueError("Tripo texture generation requires the signed DCC route")
        params = request.params
        quality = validate_texture_quality(params.get("texture_quality", DEFAULT_TEXTURE_QUALITY))
        alignment = validate_texture_alignment(params.get("texture_alignment", DEFAULT_TEXTURE_ALIGNMENT))
        prompt = TextureGuidance.from_params(params)
        if reason := prompt.validation_error():
            raise ValueError(reason)
        source = params["source_task"]
        urls: dict[str, str] = {}
        resource_set_id = None
        try:
            references = [reference.path for reference in prompt.references]
            with staged_approved_image_paths(references, params.get("__approved_local_asset_sha256")) as paths:
                if not source:
                    source = _upload_model(Path(params["source_model"]), params["__approved_local_model_sha256"], auth)
                if paths:
                    uploaded = upload_tripo_references(OssUploader(2, log_tag="Retexture"), paths, auth, prepare_shape=False)
                    urls = {reference.slot: url for reference, url in zip(prompt.references, uploaded.urls, strict=True)}
                    resource_set_id = uploaded.resource_set_id
        except RequestException:
            # No billable POST has been made. Avoid UNKNOWN status and signed storage URLs in error logs.
            raise ValueError("Could not upload the texture inputs. Review and try again.") from None
        if prompt.mode == "text":
            guidance = {"text": prompt.prompt}
            if "style_image" in urls:
                guidance["style_image"] = {"url": urls["style_image"]}
        elif prompt.mode == "image":
            guidance = {"image": {"url": urls["image"]}}
        elif prompt.images_format == "positional":
            guidance = {"images": [urls.get(view) for view in TEXTURE_VIEWS]}
        else:
            guidance = {"images": [{view: urls[view]} for view in TEXTURE_VIEWS if view in urls]}
        return RequestData(url=auth.endpoint_url, headers=auth.endpoint.headers(), auth=auth.endpoint.auth,
                           payload={"input": source, "model": TEXTURE_VERSION, "pbr": True,
                                    "texture_quality": quality, "texture_alignment": alignment, "texture_prompt": guidance},
                           timeout=120, attach_request_id=False, resource_set_id=resource_set_id)
