"""
The user-facing Elhio clients.

`ElhioClient` and `AsyncElhioClient` expose the same surface in blocking and
`async`/`await` form. Both share `_ClientBase` for client construction to guarantee
identical behavior.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

import httpx

from .env import DEFAULT_ENV_FILE, EnvFile, EnvSource
from .exceptions import ElhioError
from .filters import IdLike
from .local import LocalRunner
from .media import MediaSource, resolve_media, resolve_media_async
from .models import DetectionResult, Engine, MediaType, PredictionDetail, coerce_enum
from .predictions import (
    DEFAULT_POLL_TIMEOUT,
    AsyncPredictions,
    Predictions,
    validate_poll_interval,
)
from .predictors import AsyncPredictors, Predictors
from .probe import probe_media
from .reactions import AsyncReactions, Reactions
from .runners import AsyncRunners, Runners
from .shares import AsyncShares, Shares
from .spaces import AsyncSpaces, Spaces
from .targets import AsyncTargets, Targets
from .tokens import TokenEstimate, estimate_tokens, frames_for
from .transport import DEFAULT_BASE_URL, AsyncTransport, SyncTransport, TransportConfig

__all__ = ["AsyncElhioClient", "ElhioClient"]

#: A type alias representing a valid engine configuration.
EngineLike = Union[Engine, str]

# effective defaults. They live here rather than in the signatures because every
# env-backed parameter defaults to None, meaning "not provided" — that is what lets an
# explicit argument be told apart from an omitted one

#: The default engine to use for analysis when none is specified.
DEFAULT_ENGINE = Engine.API

#: The default locale for API responses.
DEFAULT_LOCALE = "en"

#: The default timeout in seconds for API requests.
DEFAULT_TIMEOUT = 30.0

#: The default maximum number of retries for failed requests.
DEFAULT_MAX_RETRIES = 3


def _coerce_engine(engine: EngineLike) -> Engine:
    """
    Validate an engine name.

    Args:
        engine: An `Engine` member or its string value.

    Returns:
        The matching member.

    Raises:
        ElhioError: The value is neither `"api"` nor `"local"`.
    """
    return coerce_enum(engine, Engine, field="engine")


class _ClientBase:
    """
    Configuration and validation shared by both clients.

    This resolves every setting from arguments, the environment, and `.env` exactly
    once. This ensures the synchronous and asynchronous clients cannot disagree about
    what they were told.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        space_id: Optional[IdLike] = None,
        organization_id: Optional[IdLike] = None,
        base_url: Optional[str] = None,
        engine: Optional[EngineLike] = None,
        locale: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        local_model_path: Optional[str] = None,
        env_file: EnvFile = DEFAULT_ENV_FILE,
    ) -> None:
        """
        Resolve every setting from arguments, the environment, and `.env`.

        Args:
            api_key: `ELHIO_API_KEY`. Required for every API request. A client built
                without one can only run `engine="local"` detection. Any API call it
                makes raises an error rather than going out unauthenticated.
            space_id: `ELHIO_SPACE_ID`. Required for API calls.
            organization_id: `ELHIO_ORGANIZATION_ID`. Default owner for new spaces, and
                the organization runners are scoped to.
            base_url: `ELHIO_BASE_URL`. Defaults to `https://api.elhio.com`.
            engine: `ELHIO_ENGINE`. `"api"` (default) or `"local"`.
            locale: `ELHIO_LOCALE`. Defaults to `"en"`.
            timeout: `ELHIO_TIMEOUT`. Per-request HTTP timeout. Defaults to 30.0.
            max_retries: `ELHIO_MAX_RETRIES`. Defaults to 3.
            local_model_path: `ELHIO_LOCAL_MODEL_PATH`. Only used by the local engine.
            env_file: Which env file to read. `None` disables `.env` entirely.

        Raises:
            ElhioError: API mode without an API key, or an unknown engine.

        Note:
            Every argument defaults to `None` meaning it is not provided. This is what
            lets an explicit value be told apart from an omitted one. The effective
            defaults are listed above.
        """
        env = EnvSource(env_file)

        resolved_engine = (
            engine if engine is not None else env.get_optional("ELHIO_ENGINE")
        )
        self._engine = _coerce_engine(
            DEFAULT_ENGINE if resolved_engine is None else resolved_engine
        )
        self._space_id: Optional[IdLike] = (
            space_id if space_id is not None else env.get_optional("ELHIO_SPACE_ID")
        )
        self._organization_id: Optional[IdLike] = (
            organization_id
            if organization_id is not None
            else env.get_optional("ELHIO_ORGANIZATION_ID")
        )
        self._config = TransportConfig(
            api_key=env.get_optional("ELHIO_API_KEY", api_key),
            base_url=env.get_str("ELHIO_BASE_URL", base_url, DEFAULT_BASE_URL),
            locale=env.get_str("ELHIO_LOCALE", locale, DEFAULT_LOCALE),
            timeout=env.get_float("ELHIO_TIMEOUT", timeout, DEFAULT_TIMEOUT),
            max_retries=env.get_int(
                "ELHIO_MAX_RETRIES", max_retries, DEFAULT_MAX_RETRIES
            ),
        )
        if self._engine is Engine.API and not self._config.api_key:
            raise ElhioError(
                "An API key is required for API detection. Pass api_key=..., set the "
                "ELHIO_API_KEY environment variable, or put it in a .env file (see "
                ".env.example). To run fully on-device, use "
                'ElhioClient(engine="local").'
            )
        self._local = LocalRunner(
            model_path=env.get_optional("ELHIO_LOCAL_MODEL_PATH", local_model_path)
        )

    @property
    def engine(self) -> Engine:
        """
        The default engine for `analyze`.

        Returns:
            Whichever engine was configured. Individual calls may override it.
        """
        return self._engine

    @property
    def base_url(self) -> str:
        """
        The API root this client talks to.

        Returns:
            The resolved base URL, without a trailing slash.
        """
        return self._config.base_url

    def _effective_engine(self, engine: Optional[EngineLike]) -> Engine:
        """
        Pick the engine for one call.

        Args:
            engine: A per-call override, or `None` to use the client default.

        Returns:
            The engine to use.

        Raises:
            ElhioError: The override is not a known engine.
        """
        return self._engine if engine is None else _coerce_engine(engine)

    @staticmethod
    def _declared_dimensions(
        data: bytes, media_type: MediaType, filename: Optional[str]
    ) -> Dict[str, Any]:
        """
        Probe the media for the dimensions a prediction declares on creation.

        The API reserves tokens from them. Media the probe cannot read is still
        analyzed, just without them.

        Returns:
            `width`, `height` and, for a video, `duration_seconds`, or nothing when the
            probe failed.
        """
        try:
            info = probe_media(data, media_type=media_type, filename=filename)
        except ElhioError:
            return {}
        dimensions: Dict[str, Any] = {"width": info.width, "height": info.height}
        if info.media_type.value.startswith("video/"):
            dimensions["duration_seconds"] = info.duration_seconds
        return dimensions

    @staticmethod
    def _api_result(detail: PredictionDetail) -> DetectionResult:
        """
        Phrase a finished prediction as the result `analyze` returns.

        Returns:
            The scores, overlays, and media of the prediction with `engine=API`.
        """
        return DetectionResult(
            engine=Engine.API,
            scores=detail.scores,
            prediction_id=detail.id,
            overlays=detail.overlays,
            media_url=detail.media_url,
            media_expires_at=detail.media_expires_at,
        )

    @staticmethod
    def _resolve_estimate_inputs(
        *,
        source: Optional[MediaSource],
        frames: Optional[int],
        width: Optional[int],
        height: Optional[int],
        duration_seconds: Optional[float],
        media_type: Optional[MediaType] = None,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Fill in whatever was not supplied by probing `source`.

        Probing is skipped entirely when every value is already known. This ensures the
        pure calculation never touches the filesystem.
        """
        needs_probe = (
            width is None
            or height is None
            or (frames is None and duration_seconds is None)
        )

        if needs_probe:
            if source is None:
                raise ElhioError(
                    "Nothing to estimate from. Pass a file as the first argument, or "
                    "supply frames=, width= and height= directly."
                )
            info = probe_media(source, media_type=media_type, filename=filename)
            width = info.width if width is None else width
            height = info.height if height is None else height
            if duration_seconds is None:
                duration_seconds = info.duration_seconds

        if duration_seconds is None:
            duration_seconds = 0.0
        # always derive from the *effective* duration, so an explicit duration_seconds
        # still wins over whatever the probe found
        if frames is None:
            frames = frames_for(duration_seconds)

        if width is None or height is None:
            raise ElhioError(
                "Dimensions are required. Pass width= and height=, or a file to probe."
            )
        return {
            "frames": frames,
            "width": width,
            "height": height,
            "duration_seconds": duration_seconds,
        }


class ElhioClient(_ClientBase):
    """
    Synchronous Elhio client.

    Every argument below falls back to the matching `ELHIO_*` environment variable,
    then to a `.env` file, then to the default shown. See `elhio.env`.

    Args:
        api_key: `ELHIO_API_KEY`. Required for every API request. A client built
            without one can only run `engine="local"` detection. Any API call it makes
            raises an error rather than going out unauthenticated.
        space_id: `ELHIO_SPACE_ID`. Required for API calls.
        organization_id: `ELHIO_ORGANIZATION_ID`. Default owner for `Spaces.create` and
            the organization `Runners.list` scopes to.
        base_url: `ELHIO_BASE_URL`. Defaults to `https://api.elhio.com`.
        engine: `ELHIO_ENGINE`. `"api"` (default) or `"local"`.
        locale: `ELHIO_LOCALE`. Defaults to `"en"`.
        timeout: `ELHIO_TIMEOUT`. Per-request HTTP timeout, defaults to `30.0`.
        max_retries: `ELHIO_MAX_RETRIES`. Defaults to `3`.
        local_model_path: `ELHIO_LOCAL_MODEL_PATH`. Only used by the local engine.
        env_file: Which env file to read. `None` disables `.env` entirely.
            `ELHIO_ENV_FILE` overrides the default of `.env`.
        http_client: Supply your own `httpx.Client` to control pooling or proxies.

    Example:
        ```python
        with ElhioClient(api_key=KEY, space_id=SPACE) as client:
            result = client.analyze("photo.jpg")
            print(result.max_score)
        ```
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        space_id: Optional[IdLike] = None,
        organization_id: Optional[IdLike] = None,
        base_url: Optional[str] = None,
        engine: Optional[EngineLike] = None,
        locale: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        local_model_path: Optional[str] = None,
        env_file: EnvFile = DEFAULT_ENV_FILE,
        http_client: Optional[httpx.Client] = None,
    ) -> None:
        """
        Build a synchronous client.

        Args:
            api_key: `ELHIO_API_KEY`. Required for every API request. A client built
                without one can only run `engine="local"` detection. Any API call it
                makes raises an error rather than going out unauthenticated.
            space_id: `ELHIO_SPACE_ID`. Required for API calls.
            organization_id: `ELHIO_ORGANIZATION_ID`. Default owner for new spaces,
                and the organization runners are scoped to.
            base_url: `ELHIO_BASE_URL`. Defaults to `https://api.elhio.com`.
            engine: `ELHIO_ENGINE`. `"api"` (default) or `"local"`.
            locale: `ELHIO_LOCALE`. Defaults to `"en"`.
            timeout: `ELHIO_TIMEOUT`. Per-request HTTP timeout, defaults to `30.0`.
            max_retries: `ELHIO_MAX_RETRIES`. Defaults to `3`.
            local_model_path: `ELHIO_LOCAL_MODEL_PATH`. Only used by the local engine.
            env_file: Which env file to read. `None` disables `.env` entirely.
            http_client: Supply your own `httpx.Client` to control pooling or proxies.
                When given, closing this client leaves it open.

        Raises:
            ElhioError: API mode without an API key, or an unknown engine.

        Note:
            Every argument defaults to `None` meaning it is not provided. This is what
            lets an explicit value be told apart from an omitted one. The effective
            defaults are listed above.
        """
        super().__init__(
            api_key,
            space_id=space_id,
            organization_id=organization_id,
            base_url=base_url,
            engine=engine,
            locale=locale,
            timeout=timeout,
            max_retries=max_retries,
            local_model_path=local_model_path,
            env_file=env_file,
        )
        self._transport = SyncTransport(self._config, http_client=http_client)
        # the resolved ids, not the raw arguments. They may have come from the
        # environment
        self.predictions = Predictions(self._transport, default_space_id=self._space_id)
        self.spaces = Spaces(
            self._transport, default_organization_id=self._organization_id
        )
        self.runners = Runners(
            self._transport, default_organization_id=self._organization_id
        )
        self.predictors = Predictors(self._transport)
        self.targets = Targets(self._transport)
        self.reactions = Reactions(self._transport)
        self.shares = Shares(self._transport)

    def analyze(
        self,
        source: MediaSource,
        *,
        space_id: Optional[IdLike] = None,
        engine: Optional[EngineLike] = None,
        media_type: Optional[Union[MediaType, str]] = None,
        filename: Optional[str] = None,
        user_id: Optional[IdLike] = None,
        account_id: Optional[IdLike] = None,
        poll_interval: Optional[float] = None,
        timeout: float = DEFAULT_POLL_TIMEOUT,
    ) -> DetectionResult:
        """
        Run the full detection lifecycle for one piece of media.

        In API mode this creates a prediction, uploads the bytes, confirms the upload,
        polls until processing finishes, and returns the result. In local mode it runs
        on-device and makes no network calls.

        Args:
            source: A file path, raw `bytes`, or an open binary file object.
            space_id: Overrides the client-level default for this call.
            engine: Overrides the client-level default engine for this call.
            media_type: Skips MIME detection when you already know the type.
            filename: Used for detection and for naming the uploaded file.
            user_id: Owning user, for a user-owned prediction.
            account_id: Owning service account.
            poll_interval: Fixed seconds between status polls. Leave it out for the
                growing waits of `Predictions.wait_until_done`.
            timeout: Seconds to wait for processing before giving up.

        Returns:
            A `DetectionResult`, identical in shape for either engine.

        Raises:
            PredictionFailedError: Processing ended as `failed` or `canceled`.
            ElhioTimeoutError: Processing did not finish within `timeout`.
            UnsupportedMediaTypeError: The media type is not accepted.
            LocalEngineNotInstalledError: Local was requested without the extra.
            ElhioLocalEngineError: The local engine failed. Subclasses distinguish a
                model that would not load from media that would not decode.

        Example:
            ```python
            with ElhioClient() as client:
                result = client.analyze("photo.jpg")
                for score in result.scores:
                    print(score.target.name, score.label, score.score)
            ```
        """
        data, resolved_type, name = resolve_media(
            source, media_type=media_type, filename=filename
        )

        if self._effective_engine(engine) is Engine.LOCAL:
            return self._local.analyze(data, media_type=resolved_type, filename=name)

        validate_poll_interval(poll_interval, field="poll_interval")
        prediction = self.predictions.create(
            media_type=resolved_type,
            media_size=len(data),
            space_id=space_id,
            user_id=user_id,
            account_id=account_id,
            **self._declared_dimensions(data, resolved_type, name),
        )
        self.predictions.upload(
            prediction.upload_data, data, media_type=resolved_type, filename=name
        )
        self.predictions.confirm(prediction.id)
        self.predictions.wait_until_done(
            prediction.id, interval=poll_interval, timeout=timeout
        )

        return self._api_result(self.predictions.get(prediction.id))

    def estimate_tokens(
        self,
        source: Optional[MediaSource] = None,
        *,
        space_id: Optional[IdLike] = None,
        multiplier: Optional[int] = None,
        frames: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        duration_seconds: Optional[float] = None,
        media_type: Optional[MediaType] = None,
        filename: Optional[str] = None,
    ) -> TokenEstimate:
        """
        Project what analyzing this media will cost before creating a prediction.

        `tokens = frames x resolution_cost x multiplier`. Anything not given is read
        from `source`. Anything given overrides the probe, so you can correct a single
        value without supplying the rest.

        Args:
            source: A path, `bytes` or file object to probe. Omit it and supply
                `frames`, `width` and `height` for a pure calculation.
            space_id: Whose `predictor_multiplier` to use. Defaults to the client space.
            multiplier: Skips the space lookup entirely, making this fully offline.
            frames: Overrides the frame count derived from the duration.
            width: Overrides the probed width, in pixels.
            height: Overrides the probed height, in pixels.
            duration_seconds: Overrides the probed duration, and hence the frames.
            media_type: Skips MIME detection when you already know the type.
            filename: Helps identify raw bytes, and names the file in errors.

        Returns:
            A `TokenEstimate` carrying the breakdown as well as the total.

        Raises:
            ElhioError: Values are missing or out of range, or the resolution exceeds
                the top tier.

        Note:
            This is an estimate. The API currently reserves only the minimum possible
            cost when a prediction is created, and `payed_tokens` on the finished
            prediction is authoritative. Expect the two to differ.
        """
        resolved = self._resolve_estimate_inputs(
            source=source,
            frames=frames,
            width=width,
            height=height,
            duration_seconds=duration_seconds,
            media_type=media_type,
            filename=filename,
        )
        if multiplier is None:
            multiplier = self._fetch_multiplier(space_id)
        return estimate_tokens(multiplier=multiplier, **resolved)

    def _fetch_multiplier(self, space_id: Optional[IdLike]) -> int:
        """
        Read `predictor_multiplier` off the space.

        This is the only network call `estimate_tokens` makes, and it is skipped
        entirely when `multiplier` is supplied.

        Args:
            space_id: The space to read, or `None` to use the client default.

        Returns:
            The token multiplier of the space.

        Raises:
            ElhioError: No space id is available, or the space reports no multiplier.
            ElhioNotFoundError: Unknown space, or you cannot see it.
        """
        effective = space_id if space_id is not None else self._space_id
        if effective is None:
            raise ElhioError(
                "A multiplier is required to estimate tokens. Pass multiplier=... to "
                "skip the lookup, or space_id=... (or set one on the client) so it can "
                "be read from the space."
            )
        detail = self.spaces.get(effective)
        if detail.predictor_multiplier is None:
            raise ElhioError(
                f"Space {effective} reports no predictor_multiplier. "
                f"Pass multiplier=... explicitly."
            )
        return detail.predictor_multiplier

    def close(self) -> None:
        """
        Release the underlying HTTP connection pool.

        This is unnecessary when the client is used as a context manager, which closes
        it for you.
        """
        self._transport.close()

    def __enter__(self) -> ElhioClient:
        """
        Enter a context manager.

        Returns:
            This client, unchanged.
        """
        return self

    def __exit__(self, *exc_info: Any) -> None:
        """
        Leave a context manager, closing the connection pool.

        Args:
            *exc_info: Exception details. These are ignored because closing happens
                either way.
        """
        self.close()


class AsyncElhioClient(_ClientBase):
    """
    Asynchronous Elhio client. Mirrors `ElhioClient`.

    Takes the same arguments and the same `ELHIO_*` and `.env` fallbacks. See
    `ElhioClient` for the full list.

    Example:
        ```python
        async with AsyncElhioClient(api_key=KEY, space_id=SPACE) as client:
            result = await client.analyze("photo.jpg")
        ```
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        *,
        space_id: Optional[IdLike] = None,
        organization_id: Optional[IdLike] = None,
        base_url: Optional[str] = None,
        engine: Optional[EngineLike] = None,
        locale: Optional[str] = None,
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
        local_model_path: Optional[str] = None,
        env_file: EnvFile = DEFAULT_ENV_FILE,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        """
        Build an asynchronous client.

        Args:
            api_key: `ELHIO_API_KEY`. Required for every API request. A client
                built without one can only run `engine="local"` detection. Any API
                call it makes raises an error rather than going out unauthenticated.
            space_id: `ELHIO_SPACE_ID`. Required for API calls.
            organization_id: `ELHIO_ORGANIZATION_ID`. Default owner for new spaces,
                and the organization runners are scoped to.
            base_url: `ELHIO_BASE_URL`. Defaults to `https://api.elhio.com`.
            engine: `ELHIO_ENGINE`. `"api"` (default) or `"local"`.
            locale: `ELHIO_LOCALE`. Defaults to `"en"`.
            timeout: `ELHIO_TIMEOUT`. Per-request HTTP timeout, defaults to `30.0`.
            max_retries: `ELHIO_MAX_RETRIES`. Defaults to `3`.
            local_model_path: `ELHIO_LOCAL_MODEL_PATH`. Only used by the local engine.
            env_file: Which env file to read. `None` disables `.env` entirely.
            http_client: Supply your own `httpx.AsyncClient` to control pooling or
                proxies. When given, closing this client leaves it open.

        Raises:
            ElhioError: API mode without an API key, or an unknown engine.

        Note:
            Every argument defaults to `None` meaning it is not provided. This is what
            lets an explicit value be told apart from an omitted one. The effective
            defaults are listed above.
        """
        super().__init__(
            api_key,
            space_id=space_id,
            organization_id=organization_id,
            base_url=base_url,
            engine=engine,
            locale=locale,
            timeout=timeout,
            max_retries=max_retries,
            local_model_path=local_model_path,
            env_file=env_file,
        )
        self._transport = AsyncTransport(self._config, http_client=http_client)
        # the resolved ids, not the raw arguments: they may have come from the
        # environment
        self.predictions = AsyncPredictions(
            self._transport, default_space_id=self._space_id
        )
        self.spaces = AsyncSpaces(
            self._transport, default_organization_id=self._organization_id
        )
        self.runners = AsyncRunners(
            self._transport, default_organization_id=self._organization_id
        )
        self.predictors = AsyncPredictors(self._transport)
        self.targets = AsyncTargets(self._transport)
        self.reactions = AsyncReactions(self._transport)
        self.shares = AsyncShares(self._transport)

    async def analyze(
        self,
        source: MediaSource,
        *,
        space_id: Optional[IdLike] = None,
        engine: Optional[EngineLike] = None,
        media_type: Optional[Union[MediaType, str]] = None,
        filename: Optional[str] = None,
        user_id: Optional[IdLike] = None,
        account_id: Optional[IdLike] = None,
        poll_interval: Optional[float] = None,
        timeout: float = DEFAULT_POLL_TIMEOUT,
    ) -> DetectionResult:
        """
        Run the full detection lifecycle for one piece of media.

        Returns:
            A `DetectionResult`. See `ElhioClient.analyze` for every argument and the
            errors it can raise.
        """
        data, resolved_type, name = await resolve_media_async(
            source, media_type=media_type, filename=filename
        )

        if self._effective_engine(engine) is Engine.LOCAL:
            return await self._local.analyze_async(
                data, media_type=resolved_type, filename=name
            )

        validate_poll_interval(poll_interval, field="poll_interval")
        prediction = await self.predictions.create(
            media_type=resolved_type,
            media_size=len(data),
            space_id=space_id,
            user_id=user_id,
            account_id=account_id,
            **self._declared_dimensions(data, resolved_type, name),
        )
        await self.predictions.upload(
            prediction.upload_data, data, media_type=resolved_type, filename=name
        )
        await self.predictions.confirm(prediction.id)
        await self.predictions.wait_until_done(
            prediction.id, interval=poll_interval, timeout=timeout
        )

        return self._api_result(await self.predictions.get(prediction.id))

    async def estimate_tokens(
        self,
        source: Optional[MediaSource] = None,
        *,
        space_id: Optional[IdLike] = None,
        multiplier: Optional[int] = None,
        frames: Optional[int] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        duration_seconds: Optional[float] = None,
        media_type: Optional[MediaType] = None,
        filename: Optional[str] = None,
    ) -> TokenEstimate:
        """
        Project what analyzing this media will cost before creating a prediction.

        Returns:
            A `TokenEstimate`. See `ElhioClient.estimate_tokens` for every argument.

        Warning:
            This is an estimate, not a quote. `payed_tokens` on the finished prediction
            is authoritative.
        """
        resolved = self._resolve_estimate_inputs(
            source=source,
            frames=frames,
            width=width,
            height=height,
            duration_seconds=duration_seconds,
            media_type=media_type,
            filename=filename,
        )
        if multiplier is None:
            multiplier = await self._fetch_multiplier(space_id)
        return estimate_tokens(multiplier=multiplier, **resolved)

    async def _fetch_multiplier(self, space_id: Optional[IdLike]) -> int:
        """
        Read `predictor_multiplier` off the space.

        This is the only network call `estimate_tokens` makes, and it is skipped
        entirely when `multiplier` is supplied.

        Args:
            space_id: The space to read, or `None` to use the client default.

        Returns:
            The token multiplier of the space.

        Raises:
            ElhioError: No space id is available, or the space reports no multiplier.
            ElhioNotFoundError: Unknown space, or you cannot see it.
        """
        effective = space_id if space_id is not None else self._space_id
        if effective is None:
            raise ElhioError(
                "A multiplier is required to estimate tokens. Pass multiplier=... to "
                "skip the lookup, or space_id=... (or set one on the client) so it can "
                "be read from the space."
            )
        detail = await self.spaces.get(effective)
        if detail.predictor_multiplier is None:
            raise ElhioError(
                f"Space {effective} reports no predictor_multiplier. "
                f"Pass multiplier=... explicitly."
            )
        return detail.predictor_multiplier

    async def aclose(self) -> None:
        """
        Release the underlying HTTP connection pool.

        This is unnecessary when the client is used as an async context manager.
        """
        await self._transport.aclose()

    async def __aenter__(self) -> AsyncElhioClient:
        """
        Enter an async context manager.

        Returns:
            This client, unchanged.
        """
        return self

    async def __aexit__(self, *exc_info: Any) -> None:
        """
        Leave an async context manager, closing the connection pool.

        Args:
            *exc_info: Exception details. These are ignored because closing happens
                either way.
        """
        await self.aclose()
