"""
The catalogue of metadata heuristics and the weight each one carries.

Every entry names what is being looked for in the category field and how much confidence
it carries. Its id starts with the segment it is read from.
"""

from __future__ import annotations

from ...detection import AI_GENERATED, EXPLICIT, VIOLENT, Signal

__all__ = ["METADATA_SIGNALS"]


class METADATA_SIGNALS:  # noqa: N801
    """
    The signals named so detectors reference them rather than repeating text.

    A class is used purely as a namespace. This mirrors the object literal that the
    browser extension keys into by the same names.
    """

    exif_software_vendor = Signal(
        id="exif.software.vendor",
        category=AI_GENERATED,
        label="AI tool name in EXIF Software field",
        description="The EXIF Software tag names a known AI image generator",
        confidence=85,
    )
    exif_generation_parameters = Signal(
        id="exif.source.terms",
        category=AI_GENERATED,
        label="Generation parameters in EXIF comment fields",
        description=(
            "EXIF comment/description fields contain diffusion-model generation "
            "parameters (prompt, seed, sampler, ...)"
        ),
        confidence=90,
    )
    exif_typical_ai_dimension = Signal(
        id="exif.dimension.typical",
        category=AI_GENERATED,
        label="Typical AI image dimensions",
        description=(
            "Image dimensions match a size diffusion models commonly default to "
            "(weak on its own)"
        ),
        confidence=20,
    )
    exif_camera_capture = Signal(
        id="exif.camera.capture",
        category=AI_GENERATED,
        label="Real camera capture evidence",
        description=(
            "Make/model, lens and/or capture settings are present - this is most "
            "likely a real photo, not AI generated"
        ),
        confidence=5,
        kind="authentic",
    )
    exif_gps = Signal(
        id="exif.gps.present",
        category=AI_GENERATED,
        label="GPS location data present",
        description="Real-world GPS coordinates are rarely embedded by AI generators",
        confidence=5,
        kind="authentic",
    )
    xmp_generator_vendor = Signal(
        id="xmp.creatorTool.vendor",
        category=AI_GENERATED,
        label="AI tool name in XMP CreatorTool/History",
        description=(
            "XMP CreatorTool, History, or softwareAgent names a known AI image "
            "generator"
        ),
        confidence=90,
    )
    xmp_source_terms = Signal(
        id="xmp.source.terms",
        category=AI_GENERATED,
        label="Generation parameters or AI source terms in XMP",
        description=(
            "XMP fields contain generation parameters (prompt, seed, sampler, ...) or "
            'explicit "AI generated" wording'
        ),
        confidence=90,
    )
    iptc_generator_vendor = Signal(
        id="iptc.fields.vendor",
        category=AI_GENERATED,
        label="AI tool name in IPTC caption/credit fields",
        description=(
            "IPTC Caption, Credit, Source or Special Instructions name a known AI "
            "image generator"
        ),
        confidence=80,
    )
    iptc_camera_capture = Signal(
        id="iptc.source.camera",
        category=AI_GENERATED,
        label="Camera capture wording in IPTC",
        description="IPTC Source/Credit explicitly describes a camera/digital capture",
        confidence=10,
        kind="authentic",
    )
    icc_vendor_profile = Signal(
        id="icc.profile.vendor",
        category=AI_GENERATED,
        label="AI tool name in ICC profile description",
        description=(
            "The embedded ICC color profile description names a known AI image "
            "generator (rare, but seen in some exports)"
        ),
        confidence=60,
    )
    jfif_present = Signal(
        id="jfif.present",
        category=AI_GENERATED,
        label="JFIF marker present",
        description=(
            "A JFIF (APP0) segment is common in standard JPEG encoders; on its own "
            "this says little either way"
        ),
        confidence=10,
    )
    ihdr_typical_ai_dimension = Signal(
        id="ihdr.dimension.typical",
        category=AI_GENERATED,
        label="Typical AI image dimensions (PNG)",
        description=(
            "PNG IHDR width/height match a size diffusion models commonly default to "
            "(weak on its own)"
        ),
        confidence=25,
    )
    iptc_violent_content = Signal(
        id="iptc.content.violent",
        category=VIOLENT,
        label="Violent content wording in IPTC",
        description=(
            "IPTC keywords/caption/category fields describe violent or graphic content"
        ),
        confidence=70,
        kind="violence",
    )
    iptc_explicit_content = Signal(
        id="iptc.content.explicit",
        category=EXPLICIT,
        label="Explicit content wording in IPTC",
        description=(
            "IPTC keywords/caption/category fields describe sexually explicit or adult "
            "content"
        ),
        confidence=80,
        kind="explicit",
    )
    xmp_violent_content = Signal(
        id="xmp.content.violent",
        category=VIOLENT,
        label="Violent content wording in XMP",
        description=(
            "XMP subject/description/title fields describe violent or graphic content"
        ),
        confidence=70,
        kind="violence",
    )
    xmp_explicit_content = Signal(
        id="xmp.content.explicit",
        category=EXPLICIT,
        label="Explicit content wording in XMP",
        description=(
            "XMP subject/description/title fields describe sexually explicit or adult "
            "content"
        ),
        confidence=80,
        kind="explicit",
    )
    exif_violent_content = Signal(
        id="exif.content.violent",
        category=VIOLENT,
        label="Violent content wording in EXIF description",
        description=(
            "EXIF description/comment/keyword fields describe violent or graphic "
            "content"
        ),
        confidence=70,
        kind="violence",
    )
    exif_explicit_content = Signal(
        id="exif.content.explicit",
        category=EXPLICIT,
        label="Explicit content wording in EXIF description",
        description=(
            "EXIF description/comment/keyword fields describe sexually explicit or "
            "adult content"
        ),
        confidence=80,
        kind="explicit",
    )
    png_text_generation_parameters = Signal(
        id="pngtext.source.terms",
        category=AI_GENERATED,
        label="Generation parameters in PNG text chunks",
        description=(
            "A PNG text chunk contains diffusion-model generation parameters (prompt, "
            "seed, sampler, ...), as written by Stable Diffusion, ComfyUI and "
            "Automatic1111"
        ),
        confidence=90,
    )
    png_text_vendor = Signal(
        id="pngtext.software.vendor",
        category=AI_GENERATED,
        label="AI tool name in PNG text chunks",
        description="A PNG text chunk names a known AI image generator",
        confidence=85,
    )
    png_text_violent_content = Signal(
        id="pngtext.content.violent",
        category=VIOLENT,
        label="Violent content wording in PNG text chunks",
        description="A PNG text chunk describes violent or graphic content",
        confidence=70,
        kind="violence",
    )
    png_text_explicit_content = Signal(
        id="pngtext.content.explicit",
        category=EXPLICIT,
        label="Explicit content wording in PNG text chunks",
        description="A PNG text chunk describes sexually explicit or adult content",
        confidence=80,
        kind="explicit",
    )
