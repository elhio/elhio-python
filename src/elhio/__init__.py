"""
A Python client for Elhio, which checks images and videos for problematic content.

Elhio spots AI-generated, violent, and explicit media, either through its API or, with
the `local` extra, on your own device.

Quick start:

```python
from elhio import ElhioClient

with ElhioClient(api_key="...", space_id="...") as client:
    result = client.analyze("photo.jpg")
    for score in result.scores:
        print(score.target.name, score.label, score.score)
```
"""

from importlib.metadata import PackageNotFoundError, version

from .client import AsyncElhioClient, ElhioClient
from .display import BROWSER_RENDERABLE, load_media, save, show
from .env import DEFAULT_ENV_FILE, ENV_FILE_VAR, EnvSource, read_env_file
from .exceptions import (
    ElhioAPIError,
    ElhioAuthError,
    ElhioConflictError,
    ElhioConnectionError,
    ElhioError,
    ElhioLocalEngineError,
    ElhioLocalModelError,
    ElhioMediaDecodeError,
    ElhioNotFoundError,
    ElhioPaymentRequiredError,
    ElhioRateLimitError,
    ElhioServerError,
    ElhioTimeoutError,
    ElhioUploadError,
    ElhioValidationError,
    LocalEngineNotInstalledError,
    PredictionFailedError,
    UnsupportedMediaTypeError,
)
from .filters import MAX_HISTORY, MAX_LIMIT
from .media import SUPPORTED_MEDIA_TYPES, MediaSource
from .models import (
    FILTERABLE_RUNNER_STATUSES,
    DetectionMatch,
    DetectionResult,
    Engine,
    MediaCategory,
    MediaType,
    OverlayRenderStatus,
    Page,
    Prediction,
    PredictionCreateResponse,
    PredictionDetail,
    PredictionOrder,
    PredictionOverlay,
    PredictionOverlayRef,
    PredictionPage,
    PredictionScore,
    PredictionStatus,
    PredictionStatusResponse,
    PredictionTargetRef,
    Predictor,
    PredictorOrder,
    PredictorPage,
    PredictorStatus,
    PresignedUploadData,
    Reaction,
    Runner,
    RunnerDeployment,
    RunnerOrder,
    RunnerPage,
    RunnerStatus,
    Share,
    ShareOrder,
    SharePage,
    ShareStatus,
    SortOrder,
    Space,
    SpaceDetail,
    SpaceOrder,
    SpacePage,
    SpaceStatus,
    Target,
    TargetOrder,
    TargetPage,
    TargetStatus,
)
from .predictions import AsyncPredictions, Predictions
from .predictors import AsyncPredictors, Predictors
from .probe import MediaInfo, probe_media
from .reactions import AsyncReactions, Reactions
from .runners import AsyncRunners, Runners
from .shares import AsyncShares, Shares
from .spaces import AsyncSpaces, Spaces
from .targets import AsyncTargets, Targets
from .tokens import (
    MAX_LONG_SIDE,
    RESOLUTION_TIERS,
    TokenEstimate,
    estimate_tokens,
    frames_for,
    tier_for,
)
from .transport import DEFAULT_BASE_URL

try:
    __version__ = version("elhio")
except PackageNotFoundError:  # pragma: running from an uninstalled checkout
    __version__ = "0.0.0+unknown"

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_ENV_FILE",
    "ENV_FILE_VAR",
    "FILTERABLE_RUNNER_STATUSES",
    "BROWSER_RENDERABLE",
    "MAX_HISTORY",
    "MAX_LIMIT",
    "MAX_LONG_SIDE",
    "RESOLUTION_TIERS",
    "SUPPORTED_MEDIA_TYPES",
    "ElhioClient",
    "AsyncElhioClient",
    "Predictions",
    "AsyncPredictions",
    "Spaces",
    "AsyncSpaces",
    "Predictors",
    "AsyncPredictors",
    "Targets",
    "AsyncTargets",
    "Runners",
    "AsyncRunners",
    "Reactions",
    "AsyncReactions",
    "Shares",
    "AsyncShares",
    "EnvSource",
    "read_env_file",
    "load_media",
    "save",
    "show",
    "estimate_tokens",
    "frames_for",
    "probe_media",
    "tier_for",
    "Prediction",
    "PredictionCreateResponse",
    "PredictionDetail",
    "PredictionOrder",
    "PredictionOverlay",
    "PredictionOverlayRef",
    "PredictionPage",
    "PredictionScore",
    "PredictionStatus",
    "PredictionStatusResponse",
    "PredictionTargetRef",
    "DetectionMatch",
    "DetectionResult",
    "Engine",
    "MediaCategory",
    "MediaSource",
    "MediaType",
    "OverlayRenderStatus",
    "Page",
    "Predictor",
    "PredictorOrder",
    "PredictorPage",
    "PredictorStatus",
    "PresignedUploadData",
    "Reaction",
    "Runner",
    "RunnerDeployment",
    "RunnerOrder",
    "RunnerPage",
    "RunnerStatus",
    "Share",
    "ShareOrder",
    "SharePage",
    "ShareStatus",
    "SortOrder",
    "MediaInfo",
    "Space",
    "SpaceDetail",
    "SpaceOrder",
    "SpacePage",
    "SpaceStatus",
    "Target",
    "TokenEstimate",
    "TargetOrder",
    "TargetPage",
    "TargetStatus",
    "ElhioAPIError",
    "ElhioAuthError",
    "ElhioConflictError",
    "ElhioConnectionError",
    "ElhioError",
    "ElhioLocalEngineError",
    "ElhioLocalModelError",
    "ElhioMediaDecodeError",
    "ElhioNotFoundError",
    "ElhioPaymentRequiredError",
    "ElhioRateLimitError",
    "ElhioServerError",
    "ElhioTimeoutError",
    "ElhioUploadError",
    "ElhioValidationError",
    "LocalEngineNotInstalledError",
    "PredictionFailedError",
    "UnsupportedMediaTypeError",
    "__version__",
]
