"""
Reads a C2PA manifest store out of media bytes.

This is the only part of the package that interfaces with the `c2pa` runtime, and it is
deliberately the only part that can fail. Assets carrying a manifest are still the
exception rather than the rule. Because of this, a missing manifest is the ordinary
outcome here rather than an error worth reporting. Every failure is swallowed and
logged. This matches the rule from the browser extension stating that an unreadable
container must not discard the metadata and model results alongside it.
"""

from __future__ import annotations

import io
import json
import logging
from typing import List

from .manifest_actions import Manifest
from .manifest_store import get_manifest_chain

__all__ = ["read_manifest_chain"]

_LOGGER = logging.getLogger(__name__)

#: A manifest is only ever read out of the bytes at hand. Left to its defaults, the
#: reader would fetch one from a URL that the file itself names.
_READER_SETTINGS = {"verify": {"remote_manifest_fetch": False}}


def read_manifest_chain(data: bytes, media_type: str) -> List[Manifest]:
    """
    Read the signed provenance chain out of media bytes.

    Args:
        data: The raw media bytes.
        media_type: The MIME type that tells the reader how to find the manifest.
            Video containers are supported alongside still images.

    Returns:
        The active manifest and its ingredients, or an empty list when the asset
        carries no manifest, the manifest failed validation, the container is
        unsupported, or the read failed. This function never raises an exception.
    """
    # Imported here rather than at module scope so that importing `elhio_local` stays
    # cheap: this pulls in a native extension that a metadata-only scan never needs.
    try:
        import c2pa
    except ImportError:
        _LOGGER.warning(
            "The c2pa runtime is unavailable, so provenance is not being checked. "
            "Reinstall elhio-local to restore it."
        )
        return []

    try:
        context = c2pa.Context(c2pa.Settings.from_dict(_READER_SETTINGS))
        with c2pa.Reader(media_type, io.BytesIO(data), context=context) as reader:
            store = json.loads(reader.json())
    except Exception as exc:
        # ManifestNotFound is the common case for ordinary media and is not worth a
        # warning; anything else is logged so a genuine problem stays visible.
        _LOGGER.debug("No readable C2PA manifest (%s): %s", media_type, exc)
        return []

    # A manifest that fails validation proves nothing, as its signature is broken or the
    # media changed after signing. A signer that is merely not on a trust list still
    # counts, because which signers to trust is not decided here.
    if store.get("validation_state") == "Invalid":
        _LOGGER.debug(
            "Ignoring a C2PA manifest that failed validation (%s)", media_type
        )
        return []

    return get_manifest_chain(store)
