"""
Tests for datetime handling: times read from the API and date filters sent to it.
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx

from elhio import DetectionResult, Engine, PredictionDetail, Runner, Share

from .conftest import (
    BASE_URL,
    detail_response,
    runner_response,
    share_response,
)

PREDICTIONS_URL = f"{BASE_URL}/api/v1/predictions"
BERLIN = ZoneInfo("Europe/Berlin")

# 07:00 UTC, which is 09:00 in Berlin
MADE = datetime(2026, 10, 21, 7, 0, tzinfo=UTC)


def _sent(route) -> httpx.QueryParams:
    """Extract query parameters from the last request of a mock route."""
    return route.calls.last.request.url.params


def _empty_page():
    """Mock the prediction list with an empty page."""
    return respx.get(PREDICTIONS_URL).mock(
        return_value=httpx.Response(200, json={"data": [], "count": 0})
    )


@pytest.mark.parametrize(
    "answered",
    [
        "2026-10-21T07:00:00Z",  # as the API sends it
        "2026-10-21T07:00:00.000000Z",
        "2026-10-21T07:00:00",  # naive, read as UTC
        "2026-10-21T07:00:00+00:00",
        "2026-10-21T09:00:00+02:00",  # another offset is the same moment
    ],
)
def test_a_time_is_read_as_an_aware_utc_datetime(answered):
    """Verify every timestamp form parses to the same aware UTC datetime."""
    prediction = PredictionDetail.model_validate(detail_response(created_at=answered))

    assert prediction.created_at == MADE
    assert prediction.created_at.tzinfo is UTC
    assert prediction.created_at.isoformat() == "2026-10-21T07:00:00+00:00"


def test_fraction_digits_are_kept():
    """Verify microseconds survive parsing."""
    prediction = PredictionDetail.model_validate(
        detail_response(created_at="2026-10-21T07:00:00.123456Z")
    )

    assert prediction.created_at == MADE + timedelta(microseconds=123456)


def test_every_time_attribute_is_in_utc():
    """
    Verify every datetime field of each model is aware UTC, optional ones included.
    """
    naive = "2026-10-21T07:00:00"
    detail = PredictionDetail.model_validate(
        detail_response(created_at=naive, updated_at=naive, media_expires_at=naive)
    )
    share = Share.model_validate(share_response(created_at=naive, expired_at=naive))
    runner = Runner.model_validate(
        runner_response(created_at=naive, terminated_at=naive, last_heartbeat_at=naive)
    )
    result = DetectionResult(
        engine=Engine.API, media_expires_at=MADE.astimezone(BERLIN)
    )

    times = [
        detail.created_at,
        detail.updated_at,
        detail.media_expires_at,
        share.created_at,
        share.expired_at,
        runner.created_at,
        runner.terminated_at,
        runner.last_heartbeat_at,
        result.media_expires_at,
    ]
    assert all(time == MADE and time.tzinfo is UTC for time in times)


def test_a_missing_time_stays_none():
    """Ensure an omitted optional time stays `None`."""
    runner = Runner.model_validate(runner_response())

    assert runner.terminated_at is None
    assert runner.last_heartbeat_at is None


def test_a_time_compares_with_aware_values_only():
    """
    Verify a parsed time compares with aware datetimes and raises against naive ones.
    """
    prediction = PredictionDetail.model_validate(
        detail_response(created_at="2026-10-21T07:00:00Z")
    )

    assert prediction.created_at < datetime.now(UTC)
    assert prediction.created_at.astimezone(BERLIN).hour == 9
    with pytest.raises(TypeError, match="offset-naive and offset-aware"):
        assert prediction.created_at < datetime(2026, 10, 22)


@respx.mock
def test_a_datetime_with_its_zone_is_sent_in_that_zone(client):
    """Verify an aware datetime is sent with its own offset."""
    route = _empty_page()

    client.predictions.list(
        start_date=datetime(2026, 10, 21, 9, 0, tzinfo=BERLIN),
        end_date=datetime(2026, 10, 21, 7, 0, tzinfo=UTC),
    )

    assert _sent(route)["start_date"] == "2026-10-21T09:00:00+02:00"
    assert _sent(route)["end_date"] == "2026-10-21T07:00:00+00:00"


@respx.mock
def test_a_datetime_without_a_zone_is_sent_as_utc(client):
    """Verify a naive datetime is sent as UTC with an explicit offset."""
    route = _empty_page()

    client.predictions.list(
        start_date=datetime(2026, 10, 21, 9, 0),
        end_date=datetime(2026, 10, 21, 9, 30, 0, 500),
    )

    assert _sent(route)["start_date"] == "2026-10-21T09:00:00+00:00"
    assert _sent(route)["end_date"] == "2026-10-21T09:30:00.000500+00:00"


@respx.mock
def test_a_date_is_sent_as_a_plain_day(client):
    """Verify a date is sent as a plain day."""
    route = _empty_page()

    client.predictions.list(start_date=date(2026, 10, 21), end_date=date(2026, 10, 21))

    assert _sent(route)["start_date"] == "2026-10-21"
    assert _sent(route)["end_date"] == "2026-10-21"


@pytest.mark.parametrize(
    "text",
    [
        "2026-10-21",
        "2026-10-21T09:00:00",
        "2026-10-21T09:00:00+02:00",
        "2026-10-21T07:00:00Z",
    ],
)
@respx.mock
def test_text_is_sent_as_written(client, text):
    """Verify a string is sent unchanged."""
    route = _empty_page()

    client.predictions.list(start_date=text, end_date=text)

    assert _sent(route)["start_date"] == text
    assert _sent(route)["end_date"] == text


@respx.mock
async def test_the_async_client_sends_the_same(async_client):
    """Verify the async client sends the same date filters."""
    route = _empty_page()

    await async_client.predictions.list(
        start_date=datetime(2026, 10, 21, 9, 0), end_date=date(2026, 10, 21)
    )

    assert _sent(route)["start_date"] == "2026-10-21T09:00:00+00:00"
    assert _sent(route)["end_date"] == "2026-10-21"
