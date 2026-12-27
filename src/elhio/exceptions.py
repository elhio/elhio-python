"""
Exception hierarchy for the Elhio client.

Everything raised by this package derives from `ElhioError`. This ensures a single
`except ElhioError` block catches any client failure. Below that base class, errors
split into two families: those raised locally before a request is sent, and
`ElhioAPIError` subclasses carrying a status code the server returned.

Catching specific exceptions is worthwhile when the response dictates a different
action. An `ElhioConflictError` usually means the action was already done, which is
often benign, while an `ElhioPaymentRequiredError` needs human intervention.

The on-device engine forms a third family under `ElhioLocalEngineError`. The
`elhio-local` package raises its own hierarchy rooted at `elhio_local.ElhioLocalError`,
which does not derive from anything in this package. The `elhio.local` module translates
each of those errors into the appropriate `ElhioLocalEngineError` subclass before it
reaches a caller. This keeps the promise that `except ElhioError` will catch everything
this client can raise regardless of which engine ran.

Examples:
    ```python
    from elhio import (
        PredictionFailedError,
        ElhioAuthError,
        ElhioError,
        ElhioTimeoutError,
    )

    try:
        result = client.analyze("photo.jpg")
    except ElhioAuthError:
        pass  # Handle bad or expired API key
    except PredictionFailedError as exc:
        pass  # Processing ended "failed" or "canceled". exc.status says which.
    except ElhioTimeoutError:
        pass  # Still processing when the deadline passed
    except ElhioError:
        pass  # Anything else from this client
    ```

Note:
    Values are validated locally wherever the rule is knowable without the server. Most
    mistakes raise a plain `ElhioError` before any request is sent. This is deliberate
    because a wasted round-trip produces a worse error message than a local check.
"""

from __future__ import annotations

from typing import Any, List, Optional
from uuid import UUID

__all__ = [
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
]


class ElhioError(Exception):
    """
    Base class for every error raised by this package.

    This is raised directly for local validation failures. These failures have no status
    code because no request was made.
    """


class ElhioAPIError(ElhioError):
    """
    The API returned a non-2xx response.

    This error is subclassed per status code. Catch this to handle any server-side
    failure uniformly.

    Args:
        message: Human-readable summary taken from the server `detail` when present.
        status_code: The HTTP status that produced this error.
        detail: The raw `detail` payload. This is a string for most errors, or a list
            of per-field objects for 422 errors.
        request_id: The server `x-request-id` when it sent one. This is worth quoting
            in a bug report.

    Attributes:
        status_code: The HTTP status that produced this error.
        detail: The raw `detail` payload from the server.
        request_id: The server `x-request-id`, or `None`.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int,
        detail: Any = None,
        request_id: Optional[str] = None,
    ) -> None:
        """
        Store the response metadata alongside the message.

        Args:
            message: Human-readable summary.
            status_code: The HTTP status that produced this error.
            detail: The raw `detail` payload.
            request_id: The server `x-request-id` when present.
        """
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail
        self.request_id = request_id

    def __str__(self) -> str:
        """
        Render the message with its status code prefixed.

        Returns:
            The server message behind a `[404]` style prefix. This ensures that a bare
            print of the exception still indicates which status caused it.
        """
        base = super().__str__()
        return f"[{self.status_code}] {base}" if self.status_code else base


class ElhioAuthError(ElhioAPIError):
    """
    The API key is missing, invalid, or lacks permission (401/403).

    This is also raised for 403 responses that represent authorization failures, such as
    attempting to use a predictor that is not enabled in your plan.
    """


class ElhioNotFoundError(ElhioAPIError):
    """
    The requested resource does not exist (404).

    Note:
        Several routes answer 404 for resources that exist but do not belong to you.
        This means a 404 does not strictly prove absence. Reacting to someone else's
        prediction reports the same error as reacting to an id that was never issued.
    """


class ElhioValidationError(ElhioAPIError):
    """
    The request body or parameters failed server-side validation (422).

    Reaching this usually means a value was provided that the client could not check
    locally. Anything knowable in advance is rejected before the request is made.

    Attributes:
        errors: Per-field validation errors.
    """

    @property
    def errors(self) -> List[Any]:
        """
        Per-field validation errors or an empty list.

        Returns:
            One mapping per rejected field, each containing `loc`, `msg`, and `type`.
            Returns an empty list when the server sent a plain string instead.
        """
        return self.detail if isinstance(self.detail, list) else []


class ElhioPaymentRequiredError(ElhioAPIError):
    """
    The account lacks an active subscription or a plan limit was reached (402).

    This covers both "no subscription" and "you already have as many spaces or runners
    as your plan allows". The API does not distinguish between these scenarios by status
    code.
    """


class ElhioConflictError(ElhioAPIError):
    """
    The resource clashes with one that already exists (409).

    This is raised when a space or runner name is already taken in the same context,
    when a prediction result already has a reaction, or when a prediction has already
    been shared.

    Note:
        This error is often benign. Because the client never retries a create operation,
        seeing this means the resource genuinely existed beforehand, not that a request
        was replayed.
    """


class ElhioRateLimitError(ElhioAPIError):
    """
    Too many requests (429).

    The API counts requests per route in fixed windows, per user, or per organization
    for service accounts. Requests are retried automatically up to `max_retries`, each
    after its `Retry-After`, 30 seconds at most. This error surfaces only once those
    attempts are exhausted.

    `wait_until_done` never raises it for a status check: it waits the refusal out
    within its timeout.

    Args:
        *args: Forwarded to `ElhioAPIError`.
        retry_after: Seconds the server asked us to wait when it provided this
            information.
        **kwargs: Forwarded to `ElhioAPIError`.

    Attributes:
        retry_after: Seconds left in the window, from the `Retry-After` header, or
            `None`.
    """

    def __init__(
        self, *args: Any, retry_after: Optional[float] = None, **kwargs: Any
    ) -> None:
        """
        Store the server requested wait time alongside the response metadata.

        Args:
            *args: Forwarded to `ElhioAPIError`.
            retry_after: Seconds from the `Retry-After` header.
            **kwargs: Forwarded to `ElhioAPIError`.
        """
        super().__init__(*args, **kwargs)
        self.retry_after = retry_after


class ElhioServerError(ElhioAPIError):
    """
    The API failed to handle the request (5xx).

    These are retried automatically up to `max_retries` for idempotent calls, and for
    creating a prediction and confirming its upload, which are safe to repeat. Other
    `POST` and `PATCH` calls and the removal of a runner are not replayed, so this
    surfaces at once for them.

    `wait_until_done` never raises it for a status check: it waits the failure out
    within its timeout.
    """


class ElhioConnectionError(ElhioError):
    """
    The request never reached the API (DNS, TLS, socket, or read timeout).

    This is distinct from `ElhioServerError` because nothing was processed. A create
    operation that fails this way definitely did not happen.
    """


class ElhioUploadError(ElhioError):
    """
    The presigned S3 upload was rejected.

    This is separate from `ElhioAPIError` because the failing request went to storage
    rather than the API, meaning it carries no `detail` payload.

    Args:
        message: What went wrong.
        status_code: The status storage returned when there was a response at all.

    Attributes:
        status_code: The HTTP status from storage, or `None` for a transport failure.
    """

    def __init__(self, message: str, *, status_code: Optional[int] = None) -> None:
        """
        Store the storage response status alongside the message.

        Args:
            message: What went wrong.
            status_code: The status storage returned, if any.
        """
        super().__init__(message)
        self.status_code = status_code


class ElhioTimeoutError(ElhioError):
    """
    A prediction did not reach a terminal status before the polling deadline.

    The prediction is still running server-side. Only the waiting process stopped. You
    should fetch it again later rather than resubmitting the media.

    Args:
        message: What timed out, including the last status seen.
        prediction_id: The prediction that was being polled.

    Attributes:
        prediction_id: The prediction still in flight so it can be polled again.
    """

    def __init__(self, message: str, *, prediction_id: Optional[UUID] = None) -> None:
        """
        Store which prediction was still running when the deadline passed.

        Args:
            message: What timed out, including the last status seen.
            prediction_id: The prediction that was being polled.
        """
        super().__init__(message)
        self.prediction_id = prediction_id


class PredictionFailedError(ElhioError):
    """
    A prediction reached a terminal status other than `completed`.

    Args:
        message: What happened, naming the prediction and status.
        status: The terminal status reached, either `failed` or `canceled`.
        prediction_id: The prediction that ended.

    Attributes:
        status: The terminal status reached.
        prediction_id: The prediction that ended.
    """

    def __init__(
        self, message: str, *, status: str, prediction_id: Optional[UUID] = None
    ) -> None:
        """
        Store which prediction ended and how.

        Args:
            message: What happened, naming the prediction and status.
            status: The terminal status reached.
            prediction_id: The prediction that ended.
        """
        super().__init__(message)
        self.status = status
        self.prediction_id = prediction_id


class UnsupportedMediaTypeError(ElhioError, ValueError):
    """
    The media MIME type is not one the backend accepts.

    This subclasses `ValueError` because it is a bad argument rather than a service
    failure. It is raised locally before any upload happens.
    """


class ElhioLocalEngineError(ElhioError):
    """
    The on-device engine failed.

    Every failure raised by `elhio-local` is translated into this class or one
    of its subclasses before it leaves `LocalRunner`. The engine's own exceptions do not
    derive from `ElhioError`. Without translation, a caller writing `except ElhioError`
    would catch every API failure but miss every local one.

    Catch this to handle any local-engine problem uniformly. Catch a subclass when the
    remedy differs. For example, a missing extra needs an install but a missing model
    file does not.
    """


class LocalEngineNotInstalledError(ElhioLocalEngineError, ImportError):
    """
    Local execution was requested without the optional `[local]` extra.

    This also subclasses `ImportError` so existing error handling for a missing optional
    dependency catches it. The message distinguishes an absent package from one that is
    installed but broken.
    """


class ElhioLocalModelError(ElhioLocalEngineError):
    """
    The engine is installed but its detection model could not be loaded.

    This is distinct from `LocalEngineNotInstalledError` because the remedy is
    different. The package is present and importable, so telling the user to install
    the extra is wrong advice for a model file that is missing, unreadable, or corrupt.

    Note:
        This is raised on the first call rather than at construction because the engine
        defers loading the model until something needs scoring.
    """


class ElhioMediaDecodeError(ElhioLocalEngineError, ValueError):
    """
    The engine accepts this media type but could not decode the bytes.

    This covers truncated or corrupt files, as well as videos that yield no decodable
    frames. It also subclasses `ValueError` because unreadable input is a bad argument
    rather than an engine failure. This follows the same reasoning that puts
    `UnsupportedMediaTypeError` under `ValueError`.
    """
