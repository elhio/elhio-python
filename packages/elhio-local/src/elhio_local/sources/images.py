"""
Opens still images under the limits that every source shares.

The bytes handed to the engine are untrusted, and their declared media type need not
match them. Both the metadata reader and the model open them through here, so neither
can be made to decode more, or something else, than the other.
"""

from __future__ import annotations

import io

import pillow_heif
from PIL import Image, ImageFile

from ..exceptions import MediaDecodeError

__all__ = ["MAX_PIXELS", "open_image"]

#: The most pixels a still image may have to be decoded. It admits a 48 megapixel
#: photo. A file of a few kilobytes can declare far more than that and would cost
#: gigabytes of memory to decode.
MAX_PIXELS = 50_000_000

#: The Pillow decoders an image may be opened with, which are those of the supported
#: media types. Left to choose, Pillow would try every format it knows, and some of
#: those start an external program on the bytes.
_FORMATS = ("JPEG", "PNG", "WEBP", "GIF", "HEIF")

# Pillow cannot decode HEIC unaided, and a format has to be registered before it can be
# named in `_FORMATS`.
pillow_heif.register_heif_opener()


def open_image(data: bytes) -> ImageFile.ImageFile:
    """
    Open a still image without decoding its pixels yet.

    Args:
        data: The raw image bytes.

    Returns:
        The opened image, whose header has been read.

    Raises:
        MediaDecodeError: If the image has more than `MAX_PIXELS` pixels.
        Exception: Whatever Pillow raises for bytes that are none of the supported
            formats. Each caller decides what an unreadable image means to it.
    """
    image = Image.open(io.BytesIO(data), formats=_FORMATS)
    if image.width * image.height > MAX_PIXELS:
        raise MediaDecodeError(
            f"The image is {image.width}x{image.height}, which is more than the "
            f"{MAX_PIXELS // 1_000_000} megapixels the local engine decodes."
        )
    return image
