"""
Wrapper around the optional on-device detection engine.

The engine lives in `packages/elhio-local` of this repository and ships as the
`elhio-local` package (import name `elhio_local`). Its model and runtime are heavy, so
it is an opt-in extra and is imported lazily inside the call. Importing `elhio` must
never require it.

This module manages the adaptation from the engine's raw output to `DetectionResult`.
This ensures the rest of the package never touches `elhio_local` types.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple, Type, Union
from uuid import UUID, uuid5

from pydantic import ValidationError

from .exceptions import (
    ElhioError,
    ElhioLocalEngineError,
    ElhioLocalModelError,
    ElhioMediaDecodeError,
    LocalEngineNotInstalledError,
    UnsupportedMediaTypeError,
)
from .media import MediaSource, resolve_media, resolve_media_async
from .models import (
    DetectionMatch,
    DetectionResult,
    Engine,
    MediaType,
    PredictionScore,
    PredictionTargetRef,
)

__all__ = ["LocalEngine", "LocalRunner"]

#: The hint shown when the local engine is requested but not installed.
_INSTALL_HINT = (
    "The local engine is an optional extra. Install it with:\n"
    '    pip install "elhio[local]"'
)

#: A fixed UUID namespace used to derive stable target IDs for local runs. Local runs
#: have no server-assigned target IDs, so we derive them from the label. A fixed
#: namespace keeps them reproducible across processes and releases.
_LOCAL_TARGET_NAMESPACE = UUID("6f9619ff-8b86-d011-b42d-00c04fc964ff")

#: The verdict a local score carries, keyed by target name: what the engine found, and
#: what it did not. The engine only decides whether a target is detected, so these are
#: the API's own verdicts where it has a matching one and the target name otherwise. The
#: API grades violent and explicit media in levels the engine cannot tell apart.
_LOCAL_VERDICTS: Dict[str, Tuple[str, str]] = {
    "AI-Generated": ("AI-generated or manipulated", "Authentic"),
    "Violent": ("Violent", "Safe"),
    "Explicit": ("Explicit", "Safe"),
}

#: Maps the exception name from `elhio_local.exceptions` to the `ElhioError` raised in
#: its place. The engine's hierarchy derives from nothing here, so without this map an
#: `except ElhioError` would miss every local failure. `UnsupportedMediaError` maps onto
#: the type the API path already raises for the same mistake, rather than a local-only
#: twin of it.
_LOCAL_ERROR_MAP: Dict[str, Type[ElhioError]] = {
    "UnsupportedMediaError": UnsupportedMediaTypeError,
    "MediaDecodeError": ElhioMediaDecodeError,
    "ModelLoadError": ElhioLocalModelError,
    "ElhioLocalError": ElhioLocalEngineError,
}


def _map_local_error(exc: BaseException) -> Optional[ElhioError]:
    """
    Find the `ElhioError` standing in for an engine exception.

    This matches on the MRO by module and class name rather than with `isinstance`.
    Importing `elhio_local` to get the classes would break the lazy-import guarantee for
    every caller who never asked for the local engine. It would also stop the tests that
    drive fakes.

    Args:
        exc: Whatever escaped the engine.

    Returns:
        The replacement exception to raise, or `None` when `exc` did not come from
        `elhio_local` and should propagate untouched. MRO order ensures the most
        specific match wins, so a `MediaDecodeError` resolves before its
        `ElhioLocalError` base class.
    """
    for klass in type(exc).__mro__:
        # Name alone is too weak. If an engine re-raises some other library's
        # ModelLoadError, it must not be relabelled as ours
        if klass.__module__.split(".")[0] != "elhio_local":
            continue
        target = _LOCAL_ERROR_MAP.get(klass.__name__)
        if target is not None:
            return target(str(exc))
    return None


@contextmanager
def _mapped_local_errors() -> Iterator[None]:
    """
    Translate engine exceptions into `ElhioError` for the enclosed block.

    Yields:
        Nothing. This context manager exists only for its `except` clause.

    Raises:
        ElhioLocalEngineError: Or one of its subclasses in place of the engine's own
            exception, which is kept as `__cause__`. Anything not raised by
            `elhio_local` propagates unchanged. A bug in the engine should surface as
            the bug it is rather than being disguised as a client error.
    """
    try:
        yield
    except Exception as exc:
        mapped = _map_local_error(exc)
        if mapped is None:
            raise
        raise mapped from exc


class LocalEngine(Protocol):
    """
    The contract this package expects of the local engine.

    Coding against this protocol keeps the `elhio_local` types out of this package. It
    also lets the tests substitute a fake engine so they can run without the ONNX
    runtime installed.
    """

    def analyze(self, data: bytes, media_type: str) -> List[Dict[str, Any]]:
        """
        Score media bytes.

        Args:
            data: The media to analyse.
            media_type: Its MIME type.

        Returns:
            One entry per target, which this module adapts into the shared result shape.
        """
        ...


def _load_engine(model_path: Optional[str] = None) -> LocalEngine:
    """
    Import and construct the local engine.

    Args:
        model_path: Where the ONNX model lives when the engine requires it.

    Returns:
        A constructed engine satisfying the `LocalEngine` protocol.

    Raises:
        LocalEngineNotInstalledError: If the package is absent, one of its dependencies
            is absent, or it is installed but unimportable. The error message
            distinguishes these scenarios because telling a user to install the extra
            is unhelpful advice if it is already installed.
    """
    try:
        import elhio_local
    except ModuleNotFoundError as exc:
        # engine package itself is absent: the common case, fixed by the extra
        if exc.name == "elhio_local":
            raise LocalEngineNotInstalledError(
                f"{_INSTALL_HINT}\n\n(original error: {exc})"
            ) from exc
        # something the engine depends on is missing: its install is incomplete
        raise LocalEngineNotInstalledError(
            f"elhio-local is installed but its dependency {exc.name!r} is "
            f"not. Reinstall it with: "
            f'pip install --force-reinstall "elhio[local]"'
            f"\n\n(original error: {exc})"
        ) from exc
    except ImportError as exc:
        # package exists but failed to import
        raise LocalEngineNotInstalledError(
            "elhio-local is installed but could not be imported. "
            f'Reinstall it with: pip install --force-reinstall "elhio[local]"'
            f"\n\n(original error: {exc})"
        ) from exc

    engine: LocalEngine = elhio_local.LocalDetectorEngine(model_path)
    return engine


def _score_to_int(value: float) -> int:
    """
    Convert an engine score to the 0-100 integer scale of the API.

    Args:
        value: The probability the engine reported, from 0.0 to 1.0.

    Returns:
        An integer between 0 and 100.
    """
    return max(0, min(100, round(value * 100)))


def _matches(value: Any) -> Optional[List[DetectionMatch]]:
    """
    Read the evidence list from the engine while tolerating invalid entries.

    Args:
        value: Whatever the engine provided under the `matches` key.

    Returns:
        The parsed evidence, or `None` when the engine reported no evidence. Entries
        that do not parse are skipped rather than raising an error. Partial evidence is
        still worth more than a failed analysis, which mirrors how the rest of `_adapt`
        treats malformed data.
    """
    if not isinstance(value, (list, tuple)):
        return None
    matches = []
    for entry in value:
        if not isinstance(entry, dict):
            continue
        try:
            matches.append(DetectionMatch.model_validate(entry))
        except ValidationError:
            continue
    return matches


def _verdict(name: str, detected: Optional[bool]) -> str:
    """
    Phrase the engine's decision on one target as the API phrases its verdict.

    Args:
        name: The target name the engine reported.
        detected: Whether the engine found the target, or `None` when it did not say.

    Returns:
        The verdict for a target the engine knows, and the target name otherwise or
        when the engine did not decide.
    """
    verdicts = _LOCAL_VERDICTS.get(name)
    if verdicts is None or detected is None:
        return name
    return verdicts[0] if detected else verdicts[1]


def _adapt(raw: List[Dict[str, Any]]) -> List[PredictionScore]:
    """
    Turn raw engine output into the scores the Elhio API returns.

    The engine reports the target under `label`, which becomes the score's `target`,
    and its decision under `detected`, which becomes the verdict in `label`. The
    `detected` and `matches` fields are carried through when the engine reports them
    and left as `None` when it does not, matching the behavior of the API path.

    Args:
        raw: The raw output returned by the engine, one entry per target.

    Returns:
        A list of standardized `PredictionScore` objects.
    """
    scores: List[PredictionScore] = []
    for entry in raw:
        name = entry["label"]
        raw_detected = entry.get("detected")
        detected = raw_detected if isinstance(raw_detected, bool) else None
        scores.append(
            PredictionScore(
                target=PredictionTargetRef(
                    id=uuid5(_LOCAL_TARGET_NAMESPACE, name),
                    name=name,
                    description=entry.get("description"),
                ),
                score=_score_to_int(entry["score"]),
                label=_verdict(name, detected),
                detected=detected,
                matches=_matches(entry.get("matches")),
            )
        )
    return scores


class LocalRunner:
    """
    Lazily loads and caches one engine instance, then adapts its output.

    The ONNX session load is an expensive operation. To mitigate this, the engine is
    constructed on its first use and reused for the lifetime of the client that owns
    this runner.
    """

    def __init__(
        self,
        *,
        model_path: Optional[str] = None,
        engine: Optional[LocalEngine] = None,
    ) -> None:
        """
        Prepare a runner without loading anything yet.

        Args:
            model_path: Where the ONNX model lives. This is passed through to the
                engine.
            engine: An already-constructed engine. This is mainly used for tests which
                substitute a fake engine so the test suite runs without the ONNX runtime
                installed.
        """
        self._model_path = model_path
        self._engine = engine

    def _ensure_engine(self) -> LocalEngine:
        """
        Load the engine on first use and reuse it subsequently.

        Returns:
            The cached engine. It is constructed if this is the first call.

        Raises:
            LocalEngineNotInstalledError: If the engine could not be loaded.
        """
        if self._engine is None:
            self._engine = _load_engine(self._model_path)
        return self._engine

    def _score(self, data: bytes, media_type: str) -> List[Dict[str, Any]]:
        """
        Load the engine on first use and run it on resolved media.

        The two are one step so that the async path can hand both to a thread. Loading
        the engine imports it, which would otherwise stall the event loop.

        Args:
            data: The media bytes.
            media_type: Their MIME type.

        Returns:
            The raw output of the engine.
        """
        return self._ensure_engine().analyze(data, media_type)

    def analyze(
        self,
        source: MediaSource,
        *,
        media_type: Optional[Union[MediaType, str]] = None,
        filename: Optional[str] = None,
    ) -> DetectionResult:
        """
        Run on-device detection.

        Args:
            source: A path, raw `bytes`, or an open binary file.
            media_type: Skips MIME detection when you already know the type.
            filename: Used for detection and error messages.

        Returns:
            A `DetectionResult` with `engine=LOCAL` and no `prediction_id` because
            nothing was created server-side.

        Raises:
            LocalEngineNotInstalledError: The optional engine is unavailable.
            UnsupportedMediaTypeError: The media type is not one the API accepts or is
                one the engine itself cannot score.
            ElhioMediaDecodeError: The bytes could not be decoded.
            ElhioLocalModelError: The detection model could not be loaded.
            ElhioLocalEngineError: Any other failure that occurs inside the engine.
        """
        data, resolved_type, _ = resolve_media(
            source, media_type=media_type, filename=filename
        )
        with _mapped_local_errors():
            raw = self._score(data, resolved_type.value)
        return DetectionResult(
            engine=Engine.LOCAL, scores=_adapt(raw), prediction_id=None
        )

    async def analyze_async(
        self,
        source: MediaSource,
        *,
        media_type: Optional[Union[MediaType, str]] = None,
        filename: Optional[str] = None,
    ) -> DetectionResult:
        """
        Run on-device detection without blocking the event loop.

        Args:
            source: A path, raw `bytes`, or an open binary file.
            media_type: Skips MIME detection when you already know the type.
            filename: Used for detection and error messages.

        Returns:
            A `DetectionResult` with `engine=LOCAL`.

        Raises:
            LocalEngineNotInstalledError: The optional engine is unavailable.
            UnsupportedMediaTypeError: The media type is not one the API accepts or is
                one the engine itself cannot score.
            ElhioMediaDecodeError: The bytes could not be decoded.
            ElhioLocalModelError: The detection model could not be loaded.
            ElhioLocalEngineError: Any other failure that occurs inside the engine.

        Note:
            The engine is synchronous, so the work is offloaded to a thread. This
            ensures that inference never stalls the event loop.
        """
        data, resolved_type, _ = await resolve_media_async(
            source, media_type=media_type, filename=filename
        )
        with _mapped_local_errors():
            raw = await asyncio.to_thread(self._score, data, resolved_type.value)

        return DetectionResult(
            engine=Engine.LOCAL, scores=_adapt(raw), prediction_id=None
        )
