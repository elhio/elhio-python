"""
On-device media detection for the Elhio Python client.

Everything here is reached through `LocalDetectorEngine`. This engine weighs three
independent sources against each other: signed C2PA provenance, embedded metadata, and a
vision model. The Elhio client looks up the engine on this package root, so it must
remain exported from here. Importing this package remains lightweight because neither
the model nor the C2PA runtime is loaded until the first call that requires them.

Quick start:

```python
import elhio_local

engine = elhio_local.LocalDetectorEngine()
engine.analyze(data, "image/jpeg")  # doctest: +SKIP
```
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .detection import (
    DETECTION_THRESHOLDS,
    CategoryResult,
    Signal,
    SignalMatch,
    passes_threshold,
)
from .engine import LocalDetectorEngine
from .exceptions import (
    ElhioLocalError,
    MediaDecodeError,
    ModelLoadError,
    UnsupportedMediaError,
)
from .targets import TARGETS, Target

try:
    __version__ = version("elhio-local")
except PackageNotFoundError:  # pragma: running from an uninstalled checkout
    __version__ = "0.0.0+unknown"

__all__ = [
    "DETECTION_THRESHOLDS",
    "TARGETS",
    "CategoryResult",
    "ElhioLocalError",
    "LocalDetectorEngine",
    "MediaDecodeError",
    "ModelLoadError",
    "Signal",
    "SignalMatch",
    "Target",
    "UnsupportedMediaError",
    "__version__",
    "passes_threshold",
]
