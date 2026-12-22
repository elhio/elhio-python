"""
Searches loosely typed metadata for relevant words.

Metadata segments are arbitrarily nested bags of unknown types. The interesting strings
hide in different places depending on which tool wrote the file. Rather than teaching
every detector where to look, these helpers flatten a segment into a single blob of text
and search that string. Keys are flattened alongside values because a field named
`GenerativeAI` is just as telling as a field whose value explicitly says so.
"""

from __future__ import annotations

from typing import Any, Iterable, List, Mapping, Optional

from ...detection import Signal, SignalMatch
from ...detection.terms import contains_term

__all__ = [
    "find_matching_term",
    "flatten_to_searchable_text",
    "has_any_field",
    "match_term",
]

#: The maximum depth to walk a nested segment. This stops a cyclic or pathologically
#: nested structure from running away.
_MAX_DEPTH = 4

#: The most text of one segment that is searched. What generators write is far shorter,
#: while a few kilobytes of compressed text can unpack to many megabytes that would
#: keep the search busy for seconds.
_MAX_SEARCHED_CHARACTERS = 1_000_000


def flatten_to_searchable_text(value: Any, depth: int = 0) -> str:
    """
    Flatten a nested value into a single space-separated string of keys and values.

    Args:
        value: Any part of a parsed metadata segment.
        depth: How far into the structure the current traversal has reached.

    Returns:
        Every key and primitive reachable within the depth cap joined by spaces. Bytes
        are decoded as UTF-8 with replacement. This is necessary because XMP arrives
        raw and a single misencoded byte must not result in the loss of the entire
        packet. Collecting stops once there is more text than is ever searched.
    """
    if depth > _MAX_DEPTH or value is None:
        return ""

    if isinstance(value, (bytes, bytearray)):
        return bytes(value[:_MAX_SEARCHED_CHARACTERS]).decode("utf-8", errors="replace")

    if isinstance(value, (str, int, float, bool)):
        return str(value)

    if isinstance(value, Mapping):
        nested = (
            f"{key} {flatten_to_searchable_text(item, depth + 1)}"
            for key, item in value.items()
        )
    elif isinstance(value, Iterable):
        nested = (flatten_to_searchable_text(item, depth + 1) for item in value)
    else:
        return ""

    parts: List[str] = []
    collected = 0
    for part in nested:
        parts.append(part)
        collected += len(part) + 1
        if collected > _MAX_SEARCHED_CHARACTERS:
            break
    return " ".join(parts)


def find_matching_term(segment: Any, terms: Iterable[str]) -> Optional[str]:
    """
    Find the first of several terms mentioned anywhere in a metadata segment.

    Args:
        segment: The segment to search. A value of `None` or an empty segment will match
            nothing.
        terms: The terms to look for in priority order.

    Returns:
        The first term found, or `None` if there is no match. Matching is
        case-insensitive and a term must stand as a word of its own. This means a term
        embedded inside a longer word does not match.
    """
    if not segment:
        return None
    haystack = flatten_to_searchable_text(segment)[:_MAX_SEARCHED_CHARACTERS].lower()
    return next((term for term in terms if contains_term(haystack, term.lower())), None)


def match_term(
    segment: Any, terms: Iterable[str], signal: Signal, evidence: str
) -> List[SignalMatch]:
    """
    Emit a signal when a metadata segment mentions one of several terms.

    Args:
        segment: The segment to search.
        terms: The terms to look for in priority order.
        signal: The signal to emit.
        evidence: The evidence wording, in which `{term}` stands for the term found.

    Returns:
        A list holding the match, or an empty list when no term was found.
    """
    term = find_matching_term(segment, terms)
    if term is None:
        return []
    return [SignalMatch.of(signal, evidence.format(term=term), "metadata")]


def has_any_field(segment: Any, field_names: Iterable[str]) -> bool:
    """
    Check whether a segment carries any of several fields regardless of value.

    Args:
        segment: The segment to inspect. Only its top level is examined.
        field_names: The field names to look for.

    Returns:
        Whether at least one field is present when compared case-insensitively. This is
        used when the mere presence of a reading matters more than what it actually
        says, such as finding an aperture setting.
    """
    if not isinstance(segment, Mapping) or not segment:
        return False
    wanted = {name.lower() for name in field_names}
    return any(str(key).lower() in wanted for key in segment)
