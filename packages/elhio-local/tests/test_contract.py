"""
The contract that the `elhio` client depends on.
"""

from __future__ import annotations

import contextlib
import inspect

import pytest

import elhio_local

from .conftest import png_bytes

SUPPORTED = [
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/gif",
    "image/heic",
    "video/mp4",
    "video/webm",
    "video/quicktime",
]


def test_factory_is_exported_from_the_package_root() -> None:
    """Ensure the local engine can be imported directly from the package root."""
    assert hasattr(elhio_local, "LocalDetectorEngine")


def test_constructs_with_no_arguments() -> None:
    """
    Ensure a bare constructor call works.

    The model path environment variable is usually unset.
    """
    elhio_local.LocalDetectorEngine()


def test_model_path_is_accepted_positionally() -> None:
    """Verify that the constructor accepts the model path as a positional argument."""
    sig = inspect.signature(elhio_local.LocalDetectorEngine.__init__)
    first = list(sig.parameters.values())[1]
    assert first.default is not inspect.Parameter.empty
    assert first.kind in (first.POSITIONAL_ONLY, first.POSITIONAL_OR_KEYWORD)


def test_analyze_takes_bytes_and_a_media_type() -> None:
    """
    Verify that analysis takes raw bytes and a media type and returns a list of entries.

    It must not require a path or filename because the client has already read the
    source media into memory by the time this is called.
    """
    raw = elhio_local.LocalDetectorEngine().analyze(png_bytes(), "image/png")

    assert isinstance(raw, list)
    assert raw and all(isinstance(entry, dict) for entry in raw)


def test_every_entry_has_a_label_and_a_unit_interval_score() -> None:
    """
    Verify that scores are returned as floats between 0.0 and 1.0.

    The Elhio client multiplies them by 100 to reach the scale of the API.
    """
    raw = elhio_local.LocalDetectorEngine().analyze(png_bytes(), "image/png")

    for entry in raw:
        assert isinstance(entry.get("label"), str) and entry["label"]
        assert isinstance(entry["score"], float)
        assert 0.0 <= entry["score"] <= 1.0


def test_labels_are_stable_across_calls() -> None:
    """
    Ensure labels remain entirely stable across multiple calls.

    Local target IDs are generated using a UUID5 hash of the label. Because
    of this, silently changing a label would inadvertently change the ID.
    """
    engine = elhio_local.LocalDetectorEngine()

    first = [entry["label"] for entry in engine.analyze(png_bytes(), "image/png")]
    second = [entry["label"] for entry in engine.analyze(png_bytes(), "image/png")]

    assert first == second


@pytest.mark.parametrize("media_type", SUPPORTED)
def test_every_supported_media_type_is_handled_or_cleanly_rejected(
    media_type: str,
) -> None:
    """
    Verify that the engine handles or cleanly rejects every supported media type.

    The client forwards all eight media types to the engine, and the engine must not
    fail opaquely on any of them. An explicit, documented rejection is fine.
    """
    engine = elhio_local.LocalDetectorEngine()

    with contextlib.suppress(elhio_local.ElhioLocalError):
        engine.analyze(png_bytes(), media_type)
