"""
Extracts the embedded metadata segments from image bytes.

Each segment is kept in its own key rather than merged into one flat bag. This isolation
is load-bearing because it allows an EXIF detector to scan only EXIF data. As a result,
a generator name in an IPTC caption cannot fire a signal claiming it came from the EXIF
Software tag, ensuring the evidence string remains accurate.

Everything here operates on a best-effort basis by design. An unreadable or unsupported
container is not treated as an error. It simply means the file has no metadata. This
approach ensures a missing segment does not sink a scan where the vision model and C2PA
layers would otherwise succeed.
"""

from __future__ import annotations

import io
import struct
from typing import Any, Dict, Mapping, Optional

from PIL import ExifTags, Image, ImageFile, IptcImagePlugin, PngImagePlugin

from ...targets import VIDEO_MEDIA_TYPES
from ..images import open_image

__all__ = ["RawImageMetadata", "extract_image_metadata"]

#: A parsed file's segments keyed by the standard they came from. Missing segments are
#: absent rather than empty so a detector can distinguish not present from bare.
RawImageMetadata = Dict[str, Any]

#: The IPTC IIM datasets worth naming from record 2. Anything unnamed is kept under its
#: raw `(record, dataset)` key so no data is silently dropped.
_IPTC_DATASETS = {
    5: "ObjectName",
    15: "Category",
    20: "SupplementalCategories",
    25: "Keywords",
    40: "SpecialInstructions",
    80: "Byline",
    85: "BylineTitle",
    105: "Headline",
    110: "Credit",
    115: "Source",
    116: "CopyrightNotice",
    120: "Caption",
    122: "Writer",
}

#: The eight-byte signature every PNG starts with.
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"

#: The eight bytes that open an EXIF `UserComment` stored as UTF-16.
_UNICODE_COMMENT = b"UNICODE\x00"


def extract_image_metadata(data: bytes, media_type: str) -> RawImageMetadata:
    """
    Read every metadata segment a still image carries.

    Args:
        data: The raw media bytes.
        media_type: The MIME type of the media. Video types return an empty
            dictionary because a container's provenance lives in its C2PA
            manifest rather than in EXIF.

    Returns:
        The segments found keyed by standard. Returns an empty mapping when
        the bytes carry no metadata, cannot be read, or are not a still
        image. This function never raises an exception.
    """
    if media_type in VIDEO_MEDIA_TYPES:
        return {}

    try:
        return _read_segments(data)
    except Exception:
        # Matches the browser extension, which treats an unparseable file as simply
        # having no metadata rather than failing the whole candidate.
        return {}


def _read_segments(data: bytes) -> RawImageMetadata:
    """
    Open the bytes once and collect each segment without decoding the pixels.

    Every format keeps its metadata ahead of the pixels and Pillow reads it on opening
    the file. Decoding would cost tens of milliseconds and the memory of the whole
    image for nothing. The one exception is a PNG that carries chunks behind its
    pixels, which Pillow only reaches by decoding.

    Args:
        data: The raw media bytes.

    Returns:
        Every segment that turned out to be present.
    """
    metadata: RawImageMetadata = {}

    with open_image(data) as image:
        if isinstance(image, PngImagePlugin.PngImageFile) and _has_late_chunks(data):
            image.load()

        _put(metadata, "ifd0", _read_ifd0(image))
        _put(metadata, "exif", _read_sub_ifd(image, ExifTags.IFD.Exif, ExifTags.TAGS))
        _put(
            metadata,
            "gps",
            _read_sub_ifd(image, ExifTags.IFD.GPSInfo, ExifTags.GPSTAGS),
        )
        _put(metadata, "xmp", _read_xmp(image))
        _put(metadata, "iptc", _read_iptc(image))
        _put(metadata, "icc", _read_icc(image))
        _put(metadata, "jfif", _read_jfif(image))
        _put(metadata, "png_text", _read_png_text(image))

    _put(metadata, "ihdr", _read_ihdr(data))
    return metadata


def _put(metadata: RawImageMetadata, key: str, segment: Any) -> None:
    """
    Record a segment and drop it when it turns out to be empty.

    Args:
        metadata: The mapping being built.
        key: The segment name.
        segment: What was read, which may be empty or `None`.
    """
    if segment:
        metadata[key] = segment


def _read_ifd0(image: Image.Image) -> Dict[str, Any]:
    """
    Read the primary image directory which carries make, model, and software.

    Args:
        image: The decoded image.

    Returns:
        The IFD0 tags by name excluding the pointers to the subdirectories that are read
        separately.
    """
    exif = _exif(image)
    if not exif:
        return {}
    return _name_tags(
        {
            tag: value
            for tag, value in exif.items()
            if tag not in (ExifTags.IFD.Exif, ExifTags.IFD.GPSInfo)
        },
        ExifTags.TAGS,
    )


def _read_sub_ifd(
    image: Image.Image, ifd: ExifTags.IFD, names: Dict[int, str]
) -> Dict[str, Any]:
    """
    Read one of the EXIF subdirectories.

    Args:
        image: The decoded image.
        ifd: Which subdirectory to read.
        names: The tag number to tag name mapping for that directory.

    Returns:
        The subdirectory tags by name, or an empty dictionary when absent.
    """
    exif = _exif(image)
    if not exif:
        return {}
    try:
        block = exif.get_ifd(ifd)
    except Exception:
        return {}
    return _name_tags(block or {}, names)


def _exif(image: Image.Image) -> Image.Exif:
    """
    Read the EXIF data that opening the image has found.

    Args:
        image: The opened image.

    Returns:
        The EXIF data. It is read through the base class because the PNG reader would
        decode the pixels first, to be sure of an EXIF chunk behind them. Such a chunk
        has already been read by the time this is called.
    """
    return Image.Image.getexif(image)


def _has_late_chunks(data: bytes) -> bool:
    """
    Check whether a PNG carries anything other than pixels behind its first pixels.

    Args:
        data: The raw bytes of a PNG.

    Returns:
        Whether a chunk other than `IDAT` follows the first `IDAT`, the file is
        animated, or it has no `IEND`. Those are the files in which decoding can turn
        up text, EXIF, or XMP that opening did not.
    """
    offset, seen_pixels = len(_PNG_SIGNATURE), False
    while offset + 8 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, offset)
        if kind == b"IEND":
            return False
        if kind == b"IDAT":
            seen_pixels = True
        elif seen_pixels or kind == b"acTL":
            return True
        offset += 12 + length
    return True


def _name_tags(tags: Mapping[int, Any], names: Dict[int, str]) -> Dict[str, Any]:
    """
    Key the tags of one EXIF directory by name and decode the UTF-16 text among them.

    `UserComment` may declare itself as UTF-16, and the `XP*` tags Windows writes always
    are. Read as UTF-8, which is what the text matching does with any bytes, they would
    carry a NUL between every two letters and no term would ever match.

    Args:
        tags: The tags of the directory by number.
        names: The tag number to tag name mapping for that directory.

    Returns:
        The tags by name, with a number standing in for a name the mapping lacks.
    """
    named: Dict[str, Any] = {}
    for tag, value in tags.items():
        name = names.get(tag, str(tag))
        if isinstance(value, bytes):
            if name == "UserComment" and value.startswith(_UNICODE_COMMENT):
                comment = value[len(_UNICODE_COMMENT) :]
                # The byte order is not recorded and writers disagree on it. In text
                # that is mostly ASCII, the zero byte of each pair gives it away.
                big_endian = comment[0::2].count(0) > comment[1::2].count(0)
                value = comment.decode(
                    "utf-16-be" if big_endian else "utf-16-le", errors="replace"
                )
            elif name.startswith("XP"):
                value = value.decode("utf-16-le", errors="replace")
        named[name] = value
    return named


def _read_xmp(image: Image.Image) -> Optional[str]:
    """
    Read the raw XMP packet.

    The packet is deliberately left as XML text rather than parsed. Every XMP signal is
    a case-insensitive term match over flattened text. Parsing would offer no
    benefits and would cost a `defusedxml` dependency that the native Pillow `getxmp`
    function requires.

    Args:
        image: The decoded image.

    Returns:
        The packet as text, or `None` when the file carries no XMP.
    """
    packet = image.info.get("xmp")
    if not packet:
        return None
    if isinstance(packet, (bytes, bytearray)):
        return bytes(packet).decode("utf-8", errors="replace")
    return str(packet)


def _read_iptc(image: ImageFile.ImageFile) -> Dict[Any, Any]:
    """
    Read the IPTC IIM block and name the datasets worth naming.

    Args:
        image: The decoded image. This is typed as the file-backed subclass because that
            is what `Image.open` returns and what the IPTC reader requires.

    Returns:
        The IPTC fields with record 2 datasets given their conventional names. Values
        are decoded to text because every IPTC signal is a text match.
    """
    try:
        info = IptcImagePlugin.getiptcinfo(image)
    except Exception:
        return {}
    if not info:
        return {}

    fields: Dict[Any, Any] = {}
    for key, value in info.items():
        record, dataset = key if isinstance(key, tuple) else (None, None)
        name: Any = _IPTC_DATASETS.get(dataset, key) if record == 2 else key
        fields[name] = _decode_iptc_value(value)
    return fields


def _decode_iptc_value(value: Any) -> Any:
    """
    Turn an IPTC value into text.

    Args:
        value: One field value. Pillow reports this as bytes or as a list of bytes for
            repeatable datasets such as Keywords.

    Returns:
        The value as a string or list of strings. It is left untouched if it is neither.
    """
    if isinstance(value, (bytes, bytearray)):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, (list, tuple)):
        return [_decode_iptc_value(item) for item in value]
    return value


def _read_icc(image: Image.Image) -> Dict[str, str]:
    """
    Read the description and copyright out of the embedded colour profile.

    Args:
        image: The decoded image.

    Returns:
        The text fields of the profile. This falls back to the raw profile bytes decoded
        as text when the colour management module is unavailable because the signal
        built on this is a text match either way.
    """
    profile = image.info.get("icc_profile")
    if not profile:
        return {}

    try:
        from PIL import ImageCms

        parsed = ImageCms.ImageCmsProfile(io.BytesIO(profile)).profile
        fields = {
            "ProfileDescription": parsed.profile_description or "",
            "Copyright": parsed.copyright or "",
        }
        return {key: value for key, value in fields.items() if value}
    except Exception:
        return {"ProfileDescription": bytes(profile).decode("latin-1", "replace")}


def _read_jfif(image: Image.Image) -> Dict[str, Any]:
    """
    Read the JFIF APP0 segment.

    Args:
        image: The decoded image.

    Returns:
        The JFIF fields, or an empty dictionary when the file has no APP0 segment.
        Presence is the only thing the signal cares about.
    """
    if "jfif" not in image.info:
        return {}

    density = image.info.get("jfif_density") or (None, None)
    fields = {
        "JFIFVersion": image.info.get("jfif_version"),
        "ResolutionUnit": image.info.get("jfif_unit"),
        "XResolution": density[0],
        "YResolution": density[1],
    }
    return {key: value for key, value in fields.items() if value is not None}


def _read_png_text(image: Image.Image) -> Dict[str, str]:
    """
    Read the PNG `tEXt`, `zTXt`, and `iTXt` chunks.

    Args:
        image: The opened image.

    Returns:
        The text chunks by keyword, or an empty dictionary for a non-PNG file.
    """
    if not isinstance(image, PngImagePlugin.PngImageFile):
        return {}
    # `text` decodes the pixels of a file that is not decoded yet, to be sure of the
    # chunks behind them. A file with such chunks has been decoded by now, so for any
    # other the chunks its reader collected on opening are all there are.
    chunks = image.text if image.png is None else image.png.im_text
    return dict(chunks)


def _read_ihdr(data: bytes) -> Dict[str, int]:
    """
    Read a PNG header chunk straight from the bytes.

    The header is at a fixed offset immediately after the signature. Reading it here is
    exact, whereas deriving it from the Pillow mode would require guessing the bit
    depth.

    Args:
        data: The raw media bytes.

    Returns:
        The declared dimensions, bit depth, and colour type, or an empty dictionary for
        a non-PNG or a file too short to hold a header.
    """
    if not data.startswith(_PNG_SIGNATURE) or len(data) < 26:
        return {}
    width, height, bit_depth, colour_type = struct.unpack(">IIBB", data[16:26])
    return {
        "ImageWidth": width,
        "ImageHeight": height,
        "BitDepth": bit_depth,
        "ColorType": colour_type,
    }
