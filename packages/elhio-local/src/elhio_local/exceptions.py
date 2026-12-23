"""
Everything this package raises under one base class.

The Elhio client translates each `ElhioLocalError` subclass by name into its own
hierarchy and lets anything else through untouched. Raising only these subclasses keeps
that surface small enough to catch easily. For example, a corrupt JPEG must not surface
as a raw `PIL.UnidentifiedImageError`, and a bad model must not surface as a raw
`onnxruntime` error.
"""

from __future__ import annotations

__all__ = [
    "ElhioLocalError",
    "MediaDecodeError",
    "ModelLoadError",
    "UnsupportedMediaError",
]


class ElhioLocalError(Exception):
    """
    Base class for every failure raised by the local engine.

    Callers that only want to know whether local detection worked can catch this single
    class and ignore the specific distinctions below it.
    """


class ModelLoadError(ElhioLocalError):
    """
    The ONNX model could not be found, read, loaded into a session, or run.

    This is raised on first use rather than during construction, which never touches
    the model file.
    """


class UnsupportedMediaError(ElhioLocalError, ValueError):
    """
    The media type is not one this engine can score.

    This also subclasses `ValueError` to mirror the client `UnsupportedMediaTypeError`.
    This is because providing an unsupported media type is an invalid argument rather
    than an internal failure.
    """


class MediaDecodeError(ElhioLocalError, ValueError):
    """
    The media type is supported but the bytes could not be decoded.

    This covers truncated or corrupt files as well as videos that yield no decodable
    frames.
    """
