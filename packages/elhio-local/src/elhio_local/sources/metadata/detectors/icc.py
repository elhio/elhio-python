"""
Reads signals out of the embedded colour profile.

These signals are rare and never conclusive on their own. However, some exporters stamp
their own name into the profile description. This metadata often survives edits that
strip EXIF data, which makes it worth the minor computational cost to check.
"""

from __future__ import annotations

from typing import List

from ....detection import SignalMatch
from ....detection.terms import AI_GENERATOR_VENDORS
from ..extract import RawImageMetadata
from ..signals import METADATA_SIGNALS
from ..text_match import match_term

__all__ = ["detect_icc_signals"]


def detect_icc_signals(metadata: RawImageMetadata) -> List[SignalMatch]:
    """
    Evaluate the ICC profile description for a generator name.

    Args:
        metadata: The parsed metadata segments.

    Returns:
        A list containing the ICC signal if a known vendor names itself in the profile,
        or an empty list otherwise.
    """
    return match_term(
        metadata.get("icc"),
        AI_GENERATOR_VENDORS,
        METADATA_SIGNALS.icc_vendor_profile,
        'ICC profile description matches known AI vendor "{term}"',
    )
