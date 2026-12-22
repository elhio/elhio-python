"""
Decides whether a piece of text mentions a term.

Every source matches its text against the same lists, so the rule for what counts as a
mention lives next to them.
"""

from __future__ import annotations

__all__ = ["contains_term"]


def contains_term(text: str, term: str) -> bool:
    """
    Check whether text mentions a term as a word of its own.

    Args:
        text: The lowercased text to search.
        term: The lowercase term to look for.

    Returns:
        Whether the term occurs with no letter directly before or after it. `seed` is
        found in `seed: 42` and in `noise_seed`, but not in `seeds` or `grainseed`,
        which is what keeps ordinary prose and encoded data from reading as generation
        parameters. A digit is not a letter here, because a version is routinely glued
        to a name, as in `flux1` or `dalle3`.
    """
    start = text.find(term)
    while start != -1:
        end = start + len(term)
        if not (text[start - 1 : start].isalpha() or text[end : end + 1].isalpha()):
            return True
        start = text.find(term, start + 1)
    return False
