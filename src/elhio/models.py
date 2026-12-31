"""
Typed models for the Elhio API.

These models mirror the server's OpenAPI schemas (`/api/v1/openapi.json`). Every model
ignores unknown fields so that additive backend changes never break the client.

Every `datetime` a model holds is aware and in UTC.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Dict, Generic, Iterator, List, Optional, Type, TypeVar, Union
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .exceptions import ElhioError

__all__ = [
    "DetectionMatch",
    "DetectionResult",
    "Engine",
    "FILTERABLE_RUNNER_STATUSES",
    "MediaCategory",
    "MediaType",
    "OverlayRenderStatus",
    "Page",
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
    "Predictor",
    "PredictorOrder",
    "PredictorPage",
    "PredictorStatus",
    "PresignedUploadData",
    "Reaction",
    "ResultSource",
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
    "Space",
    "SpaceDetail",
    "SpaceOrder",
    "SpacePage",
    "SpaceStatus",
    "Target",
    "TargetOrder",
    "TargetPage",
    "TargetStatus",
    "coerce_enum",
    "ensure_bool",
    "resolve_result_source",
]


class _Base(BaseModel):
    """
    Shared configuration for every response model.

    Unknown fields are ignored rather than rejected. This ensures a backend that starts
    sending a new key does not break a client released before that key existed.

    Every `datetime` field holds an aware value in UTC.
    """

    model_config = ConfigDict(extra="ignore")

    @field_validator("*", mode="after")
    @classmethod
    def _times_in_utc(cls, value: Any) -> Any:
        """
        Give every time as an aware `datetime` in UTC.

        Args:
            value: A field's validated value, of any type.

        Returns:
            A `datetime` moved to UTC, one without a zone being taken as UTC. Any other
            value is returned as it is.
        """
        if not isinstance(value, datetime):
            return value
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)


class PredictionStatus(str, Enum):
    """
    Lifecycle status of a prediction.

    A prediction advances from `PENDING_UPLOAD` through `PROCESSING` to one of three
    terminal states. Only `COMPLETED` carries results.

    Attributes:
        PENDING_UPLOAD: Created and awaiting the media bytes.
        PROCESSING: Media received and detection is running.
        COMPLETED: Finished successfully. The `scores` and `overlays` are populated.
        FAILED: Processing failed.
        CANCELED: Stopped before completion.
    """

    PENDING_UPLOAD = "pending_upload"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"

    @property
    def is_terminal(self) -> bool:
        """
        Whether the prediction has stopped moving.

        Returns:
            `True` for `COMPLETED`, `FAILED`, and `CANCELED`. Polling stops on these
            states.
        """
        return self in _TERMINAL_STATUSES


#: A set containing the terminal prediction statuses.
_TERMINAL_STATUSES = frozenset(
    {PredictionStatus.COMPLETED, PredictionStatus.FAILED, PredictionStatus.CANCELED}
)


class MediaType(str, Enum):
    """
    Media MIME types the backend accepts.

    Anything outside this set is rejected locally before an upload is attempted.

    Attributes:
        JPEG: `image/jpeg`.
        PNG: `image/png`.
        WEBP: `image/webp`.
        GIF: `image/gif`.
        HEIC: `image/heic`. Accepted by the API but not renderable by most browsers.
        MP4: `video/mp4`.
        WEBM: `video/webm`.
        QUICKTIME: `video/quicktime`. Accepted but poorly supported by browsers.
    """

    JPEG = "image/jpeg"
    PNG = "image/png"
    WEBP = "image/webp"
    GIF = "image/gif"
    HEIC = "image/heic"
    MP4 = "video/mp4"
    WEBM = "video/webm"
    QUICKTIME = "video/quicktime"


class Engine(str, Enum):
    """
    Which detection engine produced a result.

    Attributes:
        API: Elhio checks the media on its servers. This creates a prediction, so the
            result has a `prediction_id`.
        LOCAL: The optional on-device engine. Creates nothing server-side so
            the result has no `prediction_id` and cannot be shared or reacted to.
    """

    API = "api"
    LOCAL = "local"


class SortOrder(str, Enum):
    """
    Direction for a `sort_by` field.

    Shared by every list endpoint, though their defaults differ. Spaces sort ascending,
    while predictions and shares sort descending.

    Attributes:
        ASC: Ascending.
        DESC: Descending.
    """

    ASC = "asc"
    DESC = "desc"


class SpaceOrder(str, Enum):
    """
    Fields predictions can be sorted by.

    Attributes:
        NAME: Alphabetical by space name.
        CREATED_AT: By creation time. This is the server default.
    """

    NAME = "name"
    CREATED_AT = "created_at"


class PredictionOrder(str, Enum):
    """
    Fields predictions can be sorted by.

    Attributes:
        CREATED_AT: By creation time. This is the server default.
        UPDATED_AT: By the time of the last status change.
        STATUS: By status.
    """

    CREATED_AT = "created_at"
    UPDATED_AT = "updated_at"
    STATUS = "status"


class PredictorOrder(str, Enum):
    """
    Fields predictors can be sorted by.

    Attributes:
        NAME: Alphabetical by predictor name. This is the server default.
        CREATED_AT: By creation time.
    """

    NAME = "name"
    CREATED_AT = "created_at"


class TargetOrder(str, Enum):
    """
    Fields targets can be sorted by.

    Attributes:
        NAME: Alphabetical by target name. This is the server default.
        CREATED_AT: By creation time.
    """

    NAME = "name"
    CREATED_AT = "created_at"


class SpaceStatus(str, Enum):
    """
    Lifecycle status of a space as exposed publicly.

    Attributes:
        ACTIVE: Available for use.
    """

    ACTIVE = "active"


class PredictorStatus(str, Enum):
    """
    Lifecycle status of a predictor as exposed publicly.

    Attributes:
        ACTIVE: Available for use.
    """

    ACTIVE = "active"


class TargetStatus(str, Enum):
    """
    Lifecycle status of a target as exposed publicly.

    Attributes:
        ACTIVE: Available for use.
    """

    ACTIVE = "active"


class RunnerStatus(str, Enum):
    """
    Lifecycle status of a runner.

    All five values can appear on a response but only four may be used as a filter.
    Review `FILTERABLE_RUNNER_STATUSES` for details.

    Attributes:
        PENDING: Created and the deployment is starting.
        RUNNING: Serving requests.
        DRAINING: Shutting down and finishing what it has.
        FAILED: Creation or teardown failed.
        TERMINATED: Gone. Returned on a response but not accepted as a filter.
    """

    PENDING = "pending"
    RUNNING = "running"
    DRAINING = "draining"
    FAILED = "failed"
    TERMINATED = "terminated"


#: The subset of `RunnerStatus` the `statuses` filter accepts. The API models responses
#: on the full enum but filters on a narrower one, so a runner may come back with a
#: status you cannot search for.
FILTERABLE_RUNNER_STATUSES = frozenset(
    {
        RunnerStatus.PENDING,
        RunnerStatus.RUNNING,
        RunnerStatus.DRAINING,
        RunnerStatus.FAILED,
    }
)


class RunnerOrder(str, Enum):
    """
    Fields runners can be sorted by.

    Attributes:
        NAME: Alphabetical by runner name.
        CREATED_AT: By creation time. This is the server default.
    """

    NAME = "name"
    CREATED_AT = "created_at"


class RunnerDeployment(str, Enum):
    """
    Where a runner runs.

    Attributes:
        MANAGED: Elhio deploys and operates it. This is the server default.
        EXTERNAL: You run it on your own hardware and enroll it with a token. Only
            plans that allow external runners can create one.
    """

    MANAGED = "managed"
    EXTERNAL = "external"


class ShareStatus(str, Enum):
    """
    Lifecycle status of a prediction share.

    Filter-only. The API accepts these on `statuses` but returns no status field, so a
    fetched `Share` reports expiry through `Share.is_expired` instead.

    Attributes:
        ACTIVE: The link still works.
        EXPIRED: Past its `expired_at` deadline.
    """

    ACTIVE = "active"
    EXPIRED = "expired"


class ShareOrder(str, Enum):
    """
    Fields prediction shares can be sorted by.

    Attributes:
        CREATED_AT: By creation time. This is the only option and the server default.
    """

    CREATED_AT = "created_at"


class MediaCategory(str, Enum):
    """
    High-level media category a space accepts.

    Coarser than `MediaType`. A space enables `image` or `video` rather than individual
    MIME types.

    Attributes:
        IMAGE: Still images.
        VIDEO: Moving media.
    """

    IMAGE = "image"
    VIDEO = "video"


class OverlayRenderStatus(str, Enum):
    """
    Lifecycle status of an overlay render.

    Attributes:
        PROCESSING: Still being drawn. Its `output_url` is `None` until it completes.
        COMPLETED: Drawn. Its image and information are available.
        FAILED: It could not be drawn.
    """

    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


#: A type variable used for enum coercion.
E = TypeVar("E", bound=Enum)


def coerce_enum(value: Union[E, str], enum_cls: Type[E], *, field: str) -> E:
    """
    Turn a loose string into an enum member or explain what was expected.

    Callers pass plain strings like `sort_by="name"`. This validates them at the
    boundary so a typo fails locally with the valid options listed rather than returning
    a 422 from the server.

    Args:
        value: The string or enum member to coerce.
        enum_cls: The enum class to coerce the value into.
        field: The field name for the error message.

    Returns:
        The matched enum member.

    Raises:
        ElhioError: If `value` is not one of the `enum_cls` members.
    """
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except ValueError as exc:
        valid = ", ".join(repr(member.value) for member in enum_cls)
        raise ElhioError(
            f"Invalid {field}={value!r}. Expected one of: {valid}"
        ) from exc


def ensure_bool(value: object, *, field: str) -> bool:
    """
    Require a real `bool` and reject stand-ins like `1` or `"true"`.

    Boolean filters take only `True` or `False`. Strings and integers are refused rather
    than guessed at. This ensures `is_public="false"` fails loudly instead of being read
    as a truthy string.

    Note that `bool` subclasses `int`, so this check has to come before any integer
    handling.

    Args:
        value: The object to check.
        field: The field name for the error message.

    Returns:
        The boolean value if valid.

    Raises:
        ElhioError: If `value` is not `True` or `False`.
    """
    if isinstance(value, bool):
        return value
    raise ElhioError(f"Invalid {field}={value!r}. Expected a boolean: True or False")


class PresignedUploadData(_Base):
    """
    S3 presigned POST descriptor returned when a prediction is created.

    Attributes:
        url: Where to POST the media. This is not the API host and is not authenticated
            with your API key.
        fields: Policy fields that must appear in the multipart body before the file
            part, otherwise storage rejects the upload.
    """

    url: str
    fields: Dict[str, str]


class DetectionMatch(_Base):
    """
    One piece of evidence behind a score.

    The local engine weighs three independent sources against each other. These are
    signed C2PA provenance, embedded metadata, and a vision model. It reports what each
    of them found. A match is one such finding. It is not "this scored 73" but "the
    C2PA manifest names a generative tool", accompanied by the assertion that says so.

    Attributes:
        id: Stable identifier for the underlying rule, unique across all three sources.
            This is safe to branch on.
        category: Which category the rule argues about in the vocabulary of the engine
            (`aiGenerated`, `violent`, `explicit`).
        label: Short human-readable name of the rule.
        description: What the rule means and why it points the way it does.
        confidence: 0-100 indicating how strongly this evidence alone implies the
            category.
        kind: Direction of the evidence. `"authentic"` and `"safe"` argue against the
            category, while anything else argues for it.
        evidence: The specific tag, assertion, or score found in the media.
        source: Which layer reported it. `c2pa`, `metadata`, or `model`.
    """

    id: str
    category: str
    label: str
    description: Optional[str] = None
    confidence: int = Field(ge=0, le=100, description="Confidence between 0-100")
    kind: Optional[str] = None
    evidence: Optional[str] = None
    source: Optional[str] = None


class PredictionTargetRef(_Base):
    """
    The target a score is for.

    Attributes:
        id: Which detection produced the score. Match it against `Target` ids.
        name: Display name of the target in the request locale, such as
            `"AI-Generated"`.
        description: What the target looks for in the request locale.
    """

    id: UUID
    name: str
    description: Optional[str] = None


class PredictionScore(_Base):
    """
    Elhio's verdict on one target of a piece of media.

    A prediction produces one of these per enabled target. The texts arrive already
    resolved to the client locale.

    Attributes:
        target: The target the score is for.
        score: 0-100 where higher means more strongly detected. This is not a percentage
            probability.
        label: The predictor's verdict on the target, such as
            `"AI-generated or manipulated"` or `"Authentic"`.
        description: The predictor's explanation of the verdict, if it gives one.
        detected: The local engine's threshold verdict, which knows a per-category
            cutoff no caller could infer from `score` alone. This is `None` from the
            Elhio API because it does not report one.
        matches: The evidence behind the `score`. `None` from the Elhio API because it
            returns a score without its reasons. An empty list means the local engine
            looked and found nothing.

    Note:
        `detected` and `matches` are the one place the two engines differ. They are not
        local-only by design. The models ignore unknown fields, so both fill in
        automatically if the API starts returning them.
    """

    target: PredictionTargetRef
    score: int = Field(ge=0, le=100, description="Score between 0-100")
    label: str
    description: Optional[str] = None
    detected: Optional[bool] = None
    matches: Optional[List[DetectionMatch]] = None


class PredictionOverlayRef(_Base):
    """
    The overlay a render draws, such as the heatmap.

    Attributes:
        id: Server-assigned identifier.
        code: The overlay stable code, as the runner knows it. This is safe to branch
            on.
        name: Display name in the request locale.
        description: What the overlay shows in the request locale.
    """

    id: UUID
    code: str
    name: str
    description: Optional[str] = None


class PredictionOverlay(_Base):
    """
    One overlay Elhio made of a prediction's media, such as the heatmap.

    A prediction lists its overlays heatmap first. The heatmap image is the result's
    picture, which is what `picture_url` returns.

    Attributes:
        render_id: Server-assigned identifier of this render.
        status: Where the render has got to.
        overlay: Which overlay was rendered.
        output_url: A signed link to the rendered image. It is `None` until the render
            completes, once the prediction's files are gone, and for an overlay that
            renders information only.
        drawn: Whether the image shows what the overlay draws. This is `False` for a
            heatmap the predictor did not draw, whose image is the plain picture of the
            media, and for a render that has not completed.
        info: What the render says beside its image, when it fits inline.
        info_url: A signed link to what the render says, when it was too large to send
            inline.
    """

    render_id: UUID
    status: OverlayRenderStatus
    overlay: PredictionOverlayRef
    output_url: Optional[str] = None
    drawn: bool = False
    info: Optional[Dict[str, Any]] = None
    info_url: Optional[str] = None


def _picture_of(overlays: List[PredictionOverlay]) -> Optional[str]:
    """
    Find the result's picture among a prediction's overlays.

    Args:
        overlays: The overlays in the order the API lists them, heatmap first.

    Returns:
        The image of the first overlay, which is the heatmap, or `None` when there is
        none or it has no image (yet).
    """
    return overlays[0].output_url if overlays else None


class _PredictionOwner(_Base):
    """
    The mutually-exclusive owner identifiers carried by most prediction models.

    Exactly one is set to identify who the prediction belongs to. This determines who
    may react to or share it.

    Attributes:
        user_id: Owning user when a user token created it.
        account_id: Owning service account when a service account token created it.
        guest_id: Owning guest for anonymous flows in a public space. This is
            read-only here. This client always authenticates and the API assigns
            a guest owner only to predictions created without an identity, such
            as by the browser extension. It is reported so those predictions still
            round-trip, but is never set by us.
    """

    user_id: Optional[UUID] = None
    account_id: Optional[UUID] = None
    guest_id: Optional[UUID] = None


class Prediction(_PredictionOwner):
    """
    An analysis run as it appears in listings.

    This is the summary shape. `PredictionDetail` adds the results and processing
    metadata.

    Attributes:
        id: Server-assigned identifier.
        status: Where the run has got to.
        created_at: When it was created, in UTC.
        space_id: The space it belongs to, or `None` for a lab's prediction.
        lab_id: The lab it belongs to, or `None` for a space's prediction.
        space_name: That space display name.
        lab_name: That lab display name.
        user_name: Owning user display name when a user owns it.
        account_name: Owning service account name when one owns it.
        media_type: MIME type of the submitted media.
    """

    id: UUID
    status: PredictionStatus
    created_at: datetime
    space_id: Optional[UUID] = None
    lab_id: Optional[UUID] = None
    space_name: Optional[str] = None
    lab_name: Optional[str] = None
    user_name: Optional[str] = None
    account_name: Optional[str] = None
    media_type: MediaType


class PredictionCreateResponse(Prediction):
    """
    A prediction plus the one-time target for uploading its media.

    This is returned only from creation. Fetching the prediction again will not give you
    `upload_data` a second time, so upload before discarding it.

    Attributes:
        upload_data: Where and how to POST the bytes.
    """

    upload_data: PresignedUploadData


class PredictionStatusResponse(_PredictionOwner):
    """
    Just enough of a prediction to poll it.

    This is deliberately small. Polling fetches this rather than the full detail so
    waiting does not repeatedly transfer its results.

    Attributes:
        id: The prediction being polled.
        status: Where the run has got to.
    """

    id: UUID
    status: PredictionStatus


class PredictionDetail(_PredictionOwner):
    """
    A prediction with everything the API knows about it.

    This is what `predictions.get()` returns and the shape carrying the results.

    Attributes:
        id: Server-assigned identifier.
        status: Where the run has got to.
        created_at: When it was created, in UTC.
        updated_at: When it last changed status, in UTC.
        space_id: The space it belongs to, or `None` for a lab's prediction.
        lab_id: The lab it belongs to, or `None` for a space's prediction.
        predictor_id: The model that processed it.
        runner_id: The runner that served it when a dedicated one did.
        media_type: MIME type of the submitted media.
        media_size: Size of the submitted media in bytes.
        payed_tokens: What it actually cost. This is the authoritative figure against
            which `TokenEstimate` is only an estimate. It remains `None` until
            processing ends.
        scores: One score per target in the result's order. This is empty until the
            prediction is completed.
        overlays: The overlays made with the prediction, heatmap first. See
            `picture_url`.
        media_url: A signed link to the sanitized media while it is stored. It is
            `None` for a prediction whose media is not kept, and once the files are
            gone.
        media_expires_at: When the prediction's files are deleted, in UTC, for one
            whose media is not kept. It is `None` for one whose media is kept, and once
            the files are gone.
        space_name: The space display name.
        lab_name: The lab display name.
        predictor_name: The predictor display name.
        runner_name: The runner name when a dedicated one served it.
        user_name: Owning user display name.
        account_name: Owning service account name.
    """

    id: UUID
    status: PredictionStatus
    created_at: datetime
    updated_at: datetime
    space_id: Optional[UUID] = None
    lab_id: Optional[UUID] = None
    predictor_id: Optional[UUID] = None
    runner_id: Optional[UUID] = None
    media_type: MediaType
    media_size: int
    payed_tokens: Optional[int] = None
    scores: List[PredictionScore] = Field(default_factory=list)
    overlays: List[PredictionOverlay] = Field(default_factory=list)
    media_url: Optional[str] = None
    media_expires_at: Optional[datetime] = None
    space_name: Optional[str] = None
    lab_name: Optional[str] = None
    predictor_name: Optional[str] = None
    runner_name: Optional[str] = None
    user_name: Optional[str] = None
    account_name: Optional[str] = None

    @property
    def picture_url(self) -> Optional[str]:
        """
        The result's picture, which is the heatmap overlay's image.

        Returns:
            A signed link to the image, or `None` when there is no heatmap image (yet)
            or the prediction's files are gone.
        """
        return _picture_of(self.overlays)


class Space(_Base):
    """
    A container that predictions are created in as it appears in listings.

    A space fixes which predictor runs, which targets are enabled, and who owns the
    results. `SpaceDetail` is the fuller shape from `spaces.get()`.

    Attributes:
        id: Server-assigned identifier. This is what `ELHIO_SPACE_ID` holds.
        status: Lifecycle status. Only `ACTIVE` is ever returned.
        created_at: When the space was created, in UTC.
        name: Display name consisting of 3-50 characters.
        description: Longer description when one was set.
        slug: URL-safe form of the name.
        url_id: Short public identifier used in web links.
        is_default: Whether it is shown as the default space of the owner.
        is_public: Whether everyone can see it.
        user_id: Owning user when a person owns it.
        user_name: That user display name.
        user_handle: That user handle, the address of their profile.
        user_avatar_url: That user picture, if they have one.
        organization_id: Owning organization when one owns it.
        organization_name: That organization display name.
        organization_handle: That organization handle, the address of its profile.
        organization_logo_url: That organization logo, if it has one.
        predictor_id: The model this space runs.
        predictor_name: That predictor display name.
        enabled_media: Which media categories may be submitted.
        enabled_target_names: Names of the enabled detections. The detail endpoint
            returns full target objects under `enabled_targets` instead.
    """

    id: UUID
    status: SpaceStatus
    created_at: datetime
    name: str
    description: Optional[str] = None
    slug: str
    url_id: str
    is_default: bool
    is_public: bool
    user_id: Optional[UUID] = None
    user_name: Optional[str] = None
    user_handle: Optional[str] = None
    user_avatar_url: Optional[str] = None
    organization_id: Optional[UUID] = None
    organization_name: Optional[str] = None
    organization_handle: Optional[str] = None
    organization_logo_url: Optional[str] = None
    predictor_id: UUID
    predictor_name: Optional[str] = None
    enabled_media: List[MediaCategory] = Field(default_factory=list)
    enabled_target_names: List[str] = Field(default_factory=list)

    @property
    def owner_name(self) -> Optional[str]:
        """
        Display name of whoever owns this space.

        Returns:
            The organization name when an organization owns it, otherwise the user name.
            Returns `None` if the server sent neither.
        """
        return self.organization_name or self.user_name


class Predictor(_Base):
    """
    A detection model that powers a space.

    Its id is required to create a space, and its `token_multiplier` is what
    `SpaceDetail.predictor_multiplier` mirrors.

    Attributes:
        id: Server-assigned identifier used for `spaces.create(predictor_id=...)`.
        name: Display name.
        status: Lifecycle status. Only `ACTIVE` is ever returned.
        description: What the model does.
        token_multiplier: Cost multiplier for every prediction in a space using it.
        slug: URL-safe form of the name.
        url_id: Short public identifier used in web links.
        supported_media: Which media categories it can process.
        supported_target_ids: Which detections it can run.
    """

    id: UUID
    name: str
    status: PredictorStatus
    description: str
    token_multiplier: int
    slug: str
    url_id: str
    supported_media: List[MediaCategory] = Field(default_factory=list)
    supported_target_ids: List[UUID] = Field(default_factory=list)


class Target(_Base):
    """
    One detection a space can enable, such as deepfake or violence.

    Attributes:
        id: Server-assigned identifier used for `spaces.create(enabled_target_ids=...)`.
        status: Lifecycle status. Only `ACTIVE` is ever returned.
        name: Display name in the request locale.
        description: What the detection looks for in the request locale.
        reactions: Expected-result options keyed by the integer a reaction sends as
            `key_value`. For example `{1: "Real photo", 2: "AI generated"}`.
    """

    id: UUID
    status: TargetStatus
    name: str
    description: Optional[str] = None
    reactions: Dict[int, str] = Field(
        default_factory=dict,
        description=(
            "Expected-result options, e.g. {1: 'Real photo', 2: 'AI generated'}. "
            "The keys are the valid key_value choices for Reactions.create."
        ),
    )


class Reaction(_Base):
    """
    Feedback on whether one target result was correct.

    The API accepts one reaction per prediction and target, and offers no way for a
    non-admin to read or remove one afterwards. This is only ever seen as the return
    value of creating it.

    Attributes:
        id: Server-assigned identifier.
        created_at: When the feedback was recorded, in UTC.
        prediction_id: The prediction being commented on.
        target_id: Which target result the feedback concerns.
        is_positive: `True` if the detection was right.
        key_value: The expected result as a key of that target `reactions` map.
        description: Free-text comment up to 255 characters.
        media_kept: Whether the prediction's files are kept for this feedback. This is
            `False` when they were gone already and the feedback was recorded without
            them.
    """

    id: UUID
    created_at: datetime
    prediction_id: UUID
    target_id: UUID
    is_positive: bool
    key_value: Optional[int] = Field(
        default=None,
        description="The expected result, keyed into the target's `reactions` map",
    )
    description: Optional[str] = None
    media_kept: bool = False


class SpaceDetail(_Base):
    """
    A space with its full configuration.

    This is deliberately not a subclass of `Space`. The detail endpoint returns
    `enabled_targets` as full target objects, whereas the list endpoint returns
    `enabled_target_names` as plain strings. The two shapes genuinely diverge.

    Attributes:
        id: Server-assigned identifier.
        status: Lifecycle status. Only `ACTIVE` is ever returned.
        created_at: When the space was created, in UTC.
        name: Display name consisting of 3-50 characters.
        description: Longer description when one was set.
        slug: URL-safe form of the name.
        url_id: Short public identifier used in web links.
        is_default: Whether it is shown as the default space of the owner.
        is_public: Whether everyone can see it.
        user_id: Owning user when a person owns it.
        user_name: That user display name.
        user_handle: That user handle, the address of their profile.
        organization_id: Owning organization when one owns it.
        organization_name: That organization display name.
        organization_handle: That organization handle, the address of its profile.
        predictor_id: The model this space runs.
        predictor_name: That predictor display name.
        predictor_multiplier: Token cost multiplier. Mirrors the predictor
            `token_multiplier` and is what `ElhioClient.estimate_tokens` reads.
        max_media_size: Largest accepted upload in bytes when the space caps it.
        enabled_media: Which media categories may be submitted.
        enabled_targets: The enabled detections as full objects rather than names.
        dedicated_runner_ids: The runners this space's media go to, when it has its own.
    """

    id: UUID
    status: SpaceStatus
    created_at: datetime
    name: str
    description: Optional[str] = None
    slug: str
    url_id: str
    is_default: bool
    is_public: bool
    user_id: Optional[UUID] = None
    user_name: Optional[str] = None
    user_handle: Optional[str] = None
    organization_id: Optional[UUID] = None
    organization_name: Optional[str] = None
    organization_handle: Optional[str] = None
    predictor_id: UUID
    predictor_name: Optional[str] = None
    predictor_multiplier: Optional[int] = Field(
        default=None,
        description="Token cost multiplier; mirrors the predictor's token_multiplier",
    )
    max_media_size: Optional[int] = Field(default=None, description="Bytes")
    enabled_media: List[MediaCategory] = Field(default_factory=list)
    enabled_targets: List[Target] = Field(default_factory=list)
    dedicated_runner_ids: List[UUID] = Field(default_factory=list)

    @property
    def owner_name(self) -> Optional[str]:
        """
        Display name of whoever owns this space.

        Returns:
            The organization name when an organization owns it, otherwise the user name.
            Returns `None` if the server sent neither.
        """
        return self.organization_name or self.user_name


class Share(_Base):
    """
    A public link to one target result for a prediction.

    The API allows one share per prediction and offers no way to revoke it. A link lives
    until `expired_at` passes.

    Attributes:
        id: Server-assigned identifier.
        created_at: When the link was created, in UTC.
        expired_at: When it stops working, in UTC. See `is_expired`.
        prediction_id: The prediction being shared.
        target_id: Which target result the link shows.
        space_name: The owning space display name.
        expires_in: Requested lifetime in days, 1-7.
        share_url: The public link to hand out. This is the point of the object.
        picture_url: A signed link to the share's own copy of the result's picture,
            until the share ends.
        score: The shared target's score.
    """

    id: UUID
    created_at: datetime
    expired_at: datetime
    prediction_id: UUID
    target_id: UUID
    space_name: Optional[str] = None
    expires_in: int = Field(default=7, description="Lifetime in days, 1-7")
    share_url: str
    picture_url: Optional[str] = None
    score: Optional[PredictionScore] = None

    @property
    def is_expired(self) -> bool:
        """
        Whether the link has lapsed.

        Derived from `expired_at` because the API returns no status field even though it
        accepts `active` or `expired` as a filter.

        Returns:
            `True` once the expiry has passed.
        """
        return self.expired_at <= datetime.now(UTC)


class Runner(_Base):
    """
    A dedicated compute instance serving one predictor for an organization.

    Attributes:
        id: Server-assigned identifier.
        status: Where the deployment has got to. May be `TERMINATED`, which cannot be
            used as a filter.
        deployment: Whether Elhio runs it or you do.
        created_at: When the runner was created, in UTC.
        terminated_at: When it was torn down, in UTC, or `None` while it lives.
        last_heartbeat_at: When it last reported, in UTC, or `None` before it did.
        name: Display name.
        slug: URL-safe form of the name.
        url_id: Short public identifier used in web links.
        predictor_id: The model this runner serves.
        predictor_name: That predictor display name.
        organization_id: The owning organization. Runners are always org-scoped.
        organization_name: That organization display name.
    """

    id: UUID
    status: RunnerStatus
    deployment: RunnerDeployment = RunnerDeployment.MANAGED
    created_at: datetime
    terminated_at: Optional[datetime] = None
    last_heartbeat_at: Optional[datetime] = None
    name: str
    slug: str
    url_id: str
    predictor_id: UUID
    predictor_name: Optional[str] = None
    organization_id: UUID
    organization_name: Optional[str] = None


#: A type variable for elements in a page.
ItemT = TypeVar("ItemT")


class Page(BaseModel, Generic[ItemT]):
    """
    One page of results plus the total number matching the filter.

    This behaves like a list. You can iterate it, index it, and check its `len()`, while
    keeping `count` available so callers can tell whether more pages exist.

    `len(page)` is the size of this particular page. `page.count` is the total across
    all pages. Note that iterating yields items, so `dict(page)` does not produce field
    pairs. Use `model_dump()` to serialize it.
    """

    model_config = ConfigDict(extra="ignore")

    data: List[ItemT] = Field(default_factory=list)
    count: int = 0

    def __iter__(self) -> Iterator[ItemT]:  # type: ignore[override]
        """
        Iterate the items on this page.

        Yields:
            Each item in `data` in the order the server returned them.

        Note:
            This overrides the default `__iter__` behavior of pydantic so `dict(page)`
            yields items rather than field pairs. Use `model_dump()` to serialize.
        """
        return iter(self.data)

    def __len__(self) -> int:
        """
        Report how many items this page holds.

        Returns:
            The size of this page, not the total. `count` is the total.
        """
        return len(self.data)

    def __getitem__(self, index: int) -> ItemT:
        """
        Index into the page items.

        Args:
            index: Position within this page.

        Returns:
            The item at that position.
        """
        return self.data[index]

    def __bool__(self) -> bool:
        """
        Report whether this page holds anything.

        Returns:
            `False` for an empty page so `if page:` reads naturally.
        """
        return bool(self.data)

    @property
    def has_more(self) -> bool:
        """
        True when `count` exceeds what this page holds.

        This is only meaningful for a first page where `skip=0`. With a non-zero skip,
        you should compare `skip + len(page)` against `count` yourself.
        """
        return len(self.data) < self.count


#: One page of spaces as returned by `Spaces.list`.
SpacePage = Page[Space]
#: One page of predictions as returned by `Predictions.list`.
PredictionPage = Page[Prediction]
#: One page of predictors as returned by `Predictors.list`.
PredictorPage = Page[Predictor]
#: One page of targets as returned by `Targets.list`.
TargetPage = Page[Target]
#: One page of runners as returned by `Runners.list`.
RunnerPage = Page[Runner]
#: One page of shares as returned by `Shares.list`.
SharePage = Page[Share]


class DetectionResult(_Base):
    """
    The unified return type of `ElhioClient.analyze`.

    This is identical in shape whether the Elhio API or the local engine produced it.
    This ensures callers can switch engines without touching the code that reads
    results. The local engine additionally fills in each score's `detected` and
    `matches` fields which the Elhio API leaves unset. Reading them is opting into extra
    detail, not into a different shape.

    Attributes:
        engine: Which engine produced the result.
        scores: One score per target the space has enabled.
        prediction_id: The prediction Elhio created, or `None` for a local run, which
            creates none.
        overlays: The overlays Elhio made with the prediction, heatmap first. This is
            empty for a local run. See `picture_url`.
        media_url: A signed link to the sanitized media while Elhio stores it. It is
            `None` for a local run and for a prediction whose media is not kept.
        media_expires_at: When Elhio deletes the prediction's files, in UTC, for one
            whose media is not kept. It is `None` for a local run.
    """

    engine: Engine
    scores: List[PredictionScore] = Field(default_factory=list)
    prediction_id: Optional[UUID] = Field(
        default=None, description="None for local runs, which create no prediction"
    )
    overlays: List[PredictionOverlay] = Field(default_factory=list)
    media_url: Optional[str] = None
    media_expires_at: Optional[datetime] = None

    @property
    def max_score(self) -> int:
        """
        The strongest detection across every target.

        This is useful as a single number to threshold on when the specific target
        matters less than whether anything fired.

        Returns:
            The highest score in `scores` or 0 when there are none.
        """
        return max((item.score for item in self.scores), default=0)

    def score_for(self, target_id: UUID) -> Optional[int]:
        """
        Look up one target score.

        Args:
            target_id: Which detection to read.

        Returns:
            That target score, or `None` when the target is absent from the scores.
            This is different from a score of 0.
        """
        return next(
            (item.score for item in self.scores if item.target.id == target_id), None
        )

    @property
    def picture_url(self) -> Optional[str]:
        """
        The result's picture, which is the heatmap overlay's image.

        Returns:
            A signed link to the image, or `None` for a local run, when there is no
            heatmap image, or once the prediction's files are gone.
        """
        return _picture_of(self.overlays)


#: A type alias for anything carrying the scores of a prediction, whichever call
#: produced it. `ElhioClient.analyze` returns a `DetectionResult` and
#: `predictions.get()` returns a `PredictionDetail`. The helper function below reads
#: both.
ResultSource = Union[DetectionResult, PredictionDetail]


def resolve_result_source(
    source: ResultSource,
    item: PredictionScore,
    *,
    action: str,
    resource: str,
    hint: str = "",
) -> UUID:
    """
    Get the prediction id behind a result while checking the item belongs to it.

    The membership check is the local stand-in for the API 400 `Invalid target` error,
    which it raises when the target is absent from the prediction results.

    Args:
        source: A result from `analyze()` or `predictions.get()`.
        item: The score being acted on.
        action: What is about to be done with the prediction, such as `"share"`.
        resource: The plural name of what that creates, such as `"Shares"`.
        hint: A closing sentence for the error about an item that is not part of the
            result.

    Returns:
        The prediction id behind the result.

    Raises:
        ElhioError: If the source came from the local engine, meaning no prediction
            exists on the server, or if the item belongs to a different prediction.
    """
    prediction_id = (
        source.prediction_id if isinstance(source, DetectionResult) else source.id
    )
    if prediction_id is None:
        raise ElhioError(
            "This result came from the local engine, so no prediction exists on "
            f"the server to {action}. {resource} apply to API results only."
        )

    known = [existing.target.id for existing in source.scores]
    if item.target.id not in known:
        available = ", ".join(str(target_id) for target_id in known) or "none"
        raise ElhioError(
            f"target_id {item.target.id} is not part of this prediction's results "
            f"(available: {available}). {hint}".rstrip()
        )
    return prediction_id
