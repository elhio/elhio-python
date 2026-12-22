"""
Decodes media bytes into the frames the model scores.

The engine receives only a buffer and a MIME type instead of a path or filename. Because
of this, all operations here work directly from bytes. This logic lives under the model
source because the model is the only component that requires pixel data. The provenance
and metadata sources read the same buffer without ever decoding it. This is why a
metadata-only engine executes in milliseconds. Frames leave this module EXIF-rotated and
converted to RGB. Alpha channels are dropped rather than composited, which represents
the first of the four steps documented in the transform module.
"""

from __future__ import annotations

import contextlib
import io
from bisect import bisect_right
from typing import Any, Callable, Iterator, List, Optional, TypeVar, overload

from PIL import Image, ImageOps

from ...exceptions import ElhioLocalError, MediaDecodeError
from ...targets import IMAGE_MEDIA_TYPES, VIDEO_MEDIA_TYPES, unsupported_media
from ..images import open_image

__all__ = ["load_frames"]

T = TypeVar("T")

#: The most frames decoded on the way to a single sample, or in the whole walk of a clip
#: whose container reports no duration. The cap keeps a long or malformed stream from
#: turning one call into an unbounded decode.
_MAX_SEQUENTIAL_FRAMES = 900

#: The most pixels a video frame may have to be decoded, which is the largest frame the
#: Elhio API accepts as well. Several frames and the buffers of the decoder are held at
#: once, so a clip of a few kilobytes that declares larger frames would cost gigabytes.
_MAX_FRAME_PIXELS = 4096 * 4096

#: The four bytes every Matroska and WebM file starts with.
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"

#: The decoder runs with this many threads on frames larger than full HD, instead of one
#: per core. Each thread holds a frame in flight, which is most of the memory a clip of
#: large frames costs. Smaller frames keep every core, where the same limit only costs
#: time.
_LARGE_FRAME_PIXELS = 1920 * 1080
_LARGE_FRAME_THREADS = 4

#: In a clip whose container lists no keyframes, samples closer together than this are
#: reached by decoding on from the previous one. Keyframes are rarely farther apart, so
#: a seek would mostly land behind the frame the decoder already holds and decode the
#: same stretch again.
_SEEK_GAP_SECONDS = 4.0


@overload
def load_frames(
    data: bytes, media_type: str, *, max_frames: int = ...
) -> List[Image.Image]: ...


@overload
def load_frames(
    data: bytes,
    media_type: str,
    *,
    max_frames: int = ...,
    transform: Callable[[Image.Image], T],
) -> List[T]: ...


def load_frames(
    data: bytes,
    media_type: str,
    *,
    max_frames: int = 8,
    transform: Optional[Callable[[Image.Image], Any]] = None,
) -> List[Any]:
    """
    Decode media bytes into the frames to be scored.

    Args:
        data: The raw media bytes.
        media_type: The MIME type of the media. This must be one of the
            supported types.
        max_frames: How many frames to sample from a video. This is ignored
            for still images which always yield exactly one frame.
        transform: What to keep of each frame. It is applied as soon as a frame is
            decoded, so a clip is never held as a list of full-size frames.

    Returns:
        A list containing one RGB image for a still image, or up to `max_frames`
        images for a video. With a `transform`, the list holds what it returned for
        each of them instead.

    Raises:
        UnsupportedMediaError: If the media type is not supported by the engine.
        MediaDecodeError: If the bytes could not be decoded or if a video
            yielded no frames.
    """
    keep = transform or _unchanged
    if media_type in IMAGE_MEDIA_TYPES:
        return [keep(_load_image(data))]
    if media_type in VIDEO_MEDIA_TYPES:
        return _load_video_frames(data, max_frames=max_frames, keep=keep)

    raise unsupported_media(media_type)


def _unchanged(image: Image.Image) -> Image.Image:
    """
    Keep a frame as it is.

    Args:
        image: The decoded frame.

    Returns:
        The same frame.
    """
    return image


def _load_image(data: bytes) -> Image.Image:
    """
    Decode a still image.

    Args:
        data: The raw image bytes.

    Returns:
        The first frame EXIF-rotated and converted to RGB.

    Raises:
        MediaDecodeError: If the bytes do not represent a decodable image.
    """
    try:
        image = open_image(data)
        image.load()
        # the browser decodes through `createImageBitmap`, which honours EXIF
        # orientation by default. Skipping this would score phone photos sideways. It
        # is done in place: asked for a new image, Pillow copies even one that needs no
        # rotation
        ImageOps.exif_transpose(image, in_place=True)
    except ElhioLocalError:
        raise
    except Exception as exc:
        raise MediaDecodeError(f"Could not decode the image ({exc}).") from exc

    return _to_rgb(image)


def _load_video_frames(
    data: bytes, *, max_frames: int, keep: Callable[[Image.Image], Any]
) -> List[Any]:
    """
    Sample frames evenly across a video clip.

    PyAV opens a file object directly from the buffer. This means the clip is demuxed
    without ever writing anything to the disk.

    Args:
        data: The raw video bytes.
        max_frames: How many frames to sample.
        keep: What to keep of each sampled frame.

    Returns:
        What `keep` returned for up to `max_frames` RGB images in presentation order. A
        clip shorter than the requested sample count will yield fewer frames.

    Raises:
        MediaDecodeError: If the clip could not be demuxed, carries no video stream, or
            yielded no decodable frames.
    """
    # deferred: ffmpeg's bindings are the most expensive import in the package, and a
    # caller that only ever scores stills should not pay for them
    import av

    if max_frames < 1:
        raise ValueError("max_frames must be at least 1")

    # the demuxer is named rather than probed for. Left to probe, ffmpeg accepts any of
    # the hundreds of formats it knows, among them playlists and session descriptions
    # that open local files and sockets
    demuxer = "matroska" if data.startswith(_EBML_MAGIC) else "mov"

    try:
        with av.open(io.BytesIO(data), format=demuxer) as container:
            stream = next(iter(container.streams.video), None)
            if stream is None:
                raise MediaDecodeError("The file carries no video stream.")
            width, height = stream.codec_context.width, stream.codec_context.height
            _check_frame_size(width, height)
            # let ffmpeg parallelise decoding; frame extraction is the slow half
            stream.thread_type = "AUTO"
            if width * height > _LARGE_FRAME_PIXELS:
                stream.codec_context.thread_count = _LARGE_FRAME_THREADS

            frames = _seek_frames(container, stream, max_frames, keep)
            if not frames:
                frames = _walk_frames(container, stream, max_frames, keep)
    except ElhioLocalError:
        raise
    except Exception as exc:
        raise MediaDecodeError(f"Could not decode the video ({exc}).") from exc

    if not frames:
        raise MediaDecodeError("The video yielded no decodable frames.")
    return frames


def _seek_frames(
    container: Any, stream: Any, max_frames: int, keep: Callable[[Image.Image], Any]
) -> List[Any]:
    """
    Sample at evenly spaced timestamps across the whole clip.

    Targets sit at the midpoint of each of the `max_frames` equal slices. This keeps the
    sample away from the leading and trailing frames. Those are often black or
    letterboxed title cards that do not accurately represent the main content of the
    clip.

    Seeking only moves backward. It lands on the keyframe preceding a target, meaning
    the target frame itself must be reached by decoding forward. A seek therefore saves
    decoding exactly when a keyframe lies between the frame the decoder holds and the
    target, which the index of the container tells. Without such a keyframe the decoder
    walks on, since a seek would land behind it and decode the same stretch again.

    Args:
        container: The open PyAV container.
        stream: The first video stream.
        max_frames: How many frames to sample.
        keep: What to keep of each sampled frame.

    Returns:
        What `keep` returned for the decoded frames in presentation order, one per
        target reached. This returns an empty list if the clip reports no usable
        duration. That tells the caller to use the sequential fallback method.
    """
    duration = _stream_duration(stream, container)
    if duration is None or duration <= 0:
        return []

    start = stream.start_time or 0
    step = duration / max_frames
    keyframes = sorted(
        entry.timestamp
        for entry in getattr(stream, "index_entries", ())
        if entry.is_keyframe
    )
    # the guess for a container that lists no keyframes
    far_apart = bool(stream.time_base) and step * stream.time_base > _SEEK_GAP_SECONDS

    frames: List[Any] = []
    decoding: Iterator[Any] = iter(())
    reached = None
    for index in range(max_frames):
        target = start + int(step * (index + 0.5))
        # a frame can satisfy several targets at once. This happens if a clip is shorter
        # than the sample count. We only score it once
        if reached is not None and reached >= target:
            continue
        if reached is None:
            seek = True
        elif keyframes:
            seek = bisect_right(keyframes, target) > bisect_right(keyframes, reached)
        else:
            seek = far_apart
        if seek:
            try:
                container.seek(target, stream=stream)
            except Exception:
                break
            decoding = container.decode(stream)
        frame = _decode_until(decoding, target)
        if frame is None:
            break
        reached = frame.pts
        frames.append(keep(_frame_image(frame)))

    return frames


def _decode_until(decoding: Iterator[Any], target: int) -> Optional[Any]:
    """
    Decode forward to the first frame at or after a timestamp.

    Args:
        decoding: The frames the decoder yields from its current position.
        target: The timestamp to reach in `stream.time_base` units.

    Returns:
        The frame, or `None` when the stream ended first or the target lay more than
        `_MAX_SEQUENTIAL_FRAMES` frames ahead.
    """
    for decoded, frame in enumerate(decoding):
        if decoded >= _MAX_SEQUENTIAL_FRAMES:
            break
        if frame.pts is not None and frame.pts >= target:
            return frame
    return None


def _walk_frames(
    container: Any, stream: Any, max_frames: int, keep: Callable[[Image.Image], Any]
) -> List[Any]:
    """
    Sample by decoding forwards for clips reporting no duration.

    This method keeps every `stride` frame and doubles the stride whenever the sample
    overflows. This effectively spreads the result across a stream of unknown length in
    a single pass.

    Args:
        container: The open PyAV container.
        stream: The first video stream.
        max_frames: How many frames to sample.
        keep: What to keep of each sampled frame.

    Returns:
        What `keep` returned for up to `max_frames` decoded frames.
    """
    with contextlib.suppress(Exception):
        container.seek(0, stream=stream)

    kept: List[Any] = []
    stride = 1
    for index, frame in enumerate(container.decode(stream)):
        if index >= _MAX_SEQUENTIAL_FRAMES:
            break
        if index % stride:
            continue
        kept.append(keep(_frame_image(frame)))
        if len(kept) > max_frames:
            kept = kept[::2]
            stride *= 2

    return kept[:max_frames]


def _stream_duration(stream: Any, container: Any) -> Optional[int]:
    """
    Find the duration of a clip using the native time base of the stream.

    Args:
        stream: The video stream.
        container: The container which is consulted when the stream itself does not
            report a duration.

    Returns:
        The duration in `stream.time_base` units, or `None` if neither the stream nor
        the container knows it.
    """
    if stream.duration is not None:
        return int(stream.duration)
    if container.duration is not None and stream.time_base:
        # `container.duration` is in microseconds regardless of the stream's time base
        return int(container.duration / 1_000_000 / stream.time_base)
    return None


def _check_frame_size(width: int, height: int) -> None:
    """
    Refuse a video frame that is larger than the engine decodes.

    Args:
        width: The width of the frame in pixels.
        height: The height of the frame in pixels.

    Raises:
        MediaDecodeError: If the frame has more than `_MAX_FRAME_PIXELS` pixels.
    """
    if width * height > _MAX_FRAME_PIXELS:
        raise MediaDecodeError(
            f"The video is {width}x{height}, which is more than the 4096x4096 pixels "
            f"per frame the local engine decodes."
        )


def _frame_image(frame: Any) -> Image.Image:
    """
    Turn a decoded video frame into the image that is scored.

    Args:
        frame: The decoded PyAV frame.

    Returns:
        The frame as an RGB image.

    Raises:
        MediaDecodeError: If the frame is larger than the engine decodes. The size is
            checked again here because a stream may change it after its header.
    """
    _check_frame_size(frame.width, frame.height)
    # converts as `frame.to_image()` does, without its two extra full-size copies
    return Image.fromarray(frame.to_ndarray(format="rgb24"))


def _to_rgb(image: Image.Image) -> Image.Image:
    """
    Drop everything except the three color channels.

    Args:
        image: An image in any mode.

    Returns:
        The same image converted to RGB. Alpha channels are discarded rather than
        composited onto a background.
    """
    if image.mode in ("I", "I;16"):
        # a 16-bit grayscale PNG. Pillow would clip its samples to 255 rather than
        # scale them, and the model would be handed an all but white frame
        image = image.point(lambda sample: sample / 256).convert("L")
    return image if image.mode == "RGB" else image.convert("RGB")
