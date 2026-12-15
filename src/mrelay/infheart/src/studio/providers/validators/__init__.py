from .base import ModelValidator, ProviderValidationContext
from .registry import ModelValidatorRegistry
from .sd2_media_validator import SD2MediaValidator
from .seedance25_media_validator import Seedance25MediaValidator
from .minimax_video_validator import MiniMaxVideoValidator
from .minimax_h3_lite_video_validator import MiniMaxH3LiteVideoValidator
from .midjourney_video_validator import MidjourneyVideoValidator
from .kling_video_validator import KlingV4FlashVideoValidator, KlingV4VideoValidator
from .magi_video_validator import MagiVideoValidator
from .happywan_video_validator import HappyWanVideoValidator
from .image_validator import ImageValidator

ModelValidatorRegistry.register("SD2MediaValidator", SD2MediaValidator)
ModelValidatorRegistry.register("Seedance25MediaValidator", Seedance25MediaValidator)
ModelValidatorRegistry.register("MiniMaxVideoValidator", MiniMaxVideoValidator)
ModelValidatorRegistry.register("MiniMaxH3LiteVideoValidator", MiniMaxH3LiteVideoValidator)
ModelValidatorRegistry.register("MidjourneyVideoValidator", MidjourneyVideoValidator)
ModelValidatorRegistry.register("KlingV4VideoValidator", KlingV4VideoValidator)
ModelValidatorRegistry.register("KlingV4FlashVideoValidator", KlingV4FlashVideoValidator)
ModelValidatorRegistry.register("MagiVideoValidator", MagiVideoValidator)
ModelValidatorRegistry.register("HappyWanVideoValidator", HappyWanVideoValidator)
ModelValidatorRegistry.register("ImageValidator", ImageValidator)

__all__ = [
    "ModelValidator",
    "ProviderValidationContext",
    "ModelValidatorRegistry",
    "SD2MediaValidator",
    "Seedance25MediaValidator",
    "MiniMaxVideoValidator",
    "MiniMaxH3LiteVideoValidator",
    "MidjourneyVideoValidator",
    "KlingV4VideoValidator",
    "KlingV4FlashVideoValidator",
    "MagiVideoValidator",
    "HappyWanVideoValidator",
    "ImageValidator",
]
