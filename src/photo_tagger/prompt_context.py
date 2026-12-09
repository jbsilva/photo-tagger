"""
The photo's own metadata as text for the model: location, camera, capture date, and keywords.

It is what turns a context read (see :func:`photo_tagger.metadata.read_image_context`) into the part
of the prompt that tells the model what the photo already says, so the answer agrees with it. The
GUI also uses the camera and location helpers for the detail pane. Pure: no ExifTool here.
"""

from photo_tagger.config import (
    CITY_TAGS,
    COUNTRY_TAGS,
    TAG_EXIF_DATE_TIME_ORIGINAL,
    TAG_EXIF_LENS_MODEL,
    TAG_EXIF_MODEL,
)


# Cap on any single untrusted EXIF/XMP field spliced into the user prompt. Collapsing line breaks
# stops crafted photo metadata from spoofing the authoritative "Photographer's note" block.
_MAX_METADATA_FIELD_CHARS = 200


def _labeled_position(position: str) -> str:
    """
    Name the latitude and the longitude in ExifTool's numeric GPS position.

    Read with ``-n``, ExifTool gives ``"38.7 -9.1"``: two bare numbers, with no N/S or E/W and no
    hint which one is the latitude. A value in any other form is returned as it is.
    """
    match position.split():
        case [latitude, longitude]:
            try:
                float(latitude)
                float(longitude)
            except ValueError:
                return position
            return f"latitude {latitude}, longitude {longitude}"
        case _:
            return position


def _sanitize_field(value: str, *, limit: int = _MAX_METADATA_FIELD_CHARS) -> str:
    """Flatten whitespace and newlines and cap *value* so EXIF text stays on one prompt line."""
    collapsed = " ".join(value.split())
    return collapsed[:limit]


def _first_present(values: dict[str, str], *tags: str) -> str | None:
    """Return the first non-empty value in *values* lookup-ordered by *tags*."""
    for tag in tags:
        if (raw := values.get(tag)) and (stripped := raw.strip()):
            return stripped
    return None


def select_camera_fields(
    camera_info: dict[str, str],
) -> tuple[str | None, str | None, str | None]:
    """Return ``(model, lens, capture_date)`` from a :data:`CAMERA_TAGS` mapping."""
    return (
        camera_info.get(TAG_EXIF_MODEL),
        camera_info.get(TAG_EXIF_LENS_MODEL),
        camera_info.get(TAG_EXIF_DATE_TIME_ORIGINAL),
    )


def select_location(location_tags: dict[str, str]) -> tuple[str | None, str | None]:
    """
    Return ``(city, country)`` from a :data:`LOCATION_TAGS` mapping.

    XMP-photoshop and IPTC each define their own city/country fields, so this picks the first
    present in each category. The prompt's Location line and the CSV report's columns both read the
    place through it, so the two always agree.
    """
    return (
        _first_present(location_tags, *CITY_TAGS),
        _first_present(location_tags, *COUNTRY_TAGS),
    )


def _camera_lines(camera_info: dict[str, str]) -> list[str]:
    """Render ``EXIF:Model`` / ``EXIF:LensModel`` / ``EXIF:DateTimeOriginal`` lines."""
    fields = (
        ("Camera", TAG_EXIF_MODEL),
        ("Lens", TAG_EXIF_LENS_MODEL),
        ("Captured", TAG_EXIF_DATE_TIME_ORIGINAL),
    )
    lines: list[str] = []
    for label, tag in fields:
        raw = camera_info.get(tag)
        if not raw:
            continue
        clean = _sanitize_field(raw)
        if clean:
            lines.append(f"- {label}: {clean}")
    return lines


def prompt_with_hint(base_prompt: str, hint: str | None) -> str:
    """
    Append a photographer's note to *base_prompt*; return it unchanged when *hint* is blank.

    The note is framed as authoritative, unlike the Existing Metadata block (which the system prompt
    tells the model to distrust on conflict): a hint exists precisely because the model misread the
    image ("that animal is a deer, not a boar"), so on conflict the note must win.
    """
    hint = (hint or "").strip()
    if not hint:
        return base_prompt
    return (
        f"{base_prompt.strip()}\n\n"
        f"Photographer's note about this photo: {hint}\n"
        "The photographer knows what is in the photo. If this note conflicts with your own "
        "identification, trust the note."
    )


def build_contextual_prompt(  # noqa: PLR0913 - each kwarg renders an independent section.
    base_prompt: str,
    flat_keywords: list[str],
    location_tags: dict[str, str],
    gps_info: dict[str, str],
    max_prompt_flat_keywords: int = 4,
    *,
    camera_info: dict[str, str] | None = None,
) -> str:
    """
    Create a concise user prompt that surfaces existing photo metadata.

    *camera_info* is a mapping of ExifTool tag names (``EXIF:Model`` etc.) to their string values.
    When present, equipment and capture-date hints are appended so the model can take cues from the
    gear used (macro lens, telephoto, wide angle) and the time of year.
    """
    metadata_lines: list[str] = []

    # Cleaned first, then deduplicated: "Beach" and "Beach\n" are one keyword once flattened.
    cleaned: dict[str, str] = {}
    for keyword in flat_keywords:
        if clean := _sanitize_field(keyword):
            cleaned.setdefault(clean.casefold(), clean)
    if unique_keywords := list(cleaned.values()):
        selected = unique_keywords[:max_prompt_flat_keywords]
        line = "- Existing Keywords: " + ", ".join(selected)
        if len(unique_keywords) > max_prompt_flat_keywords:
            line += ", ..."
        metadata_lines.append(line)

    # Each part is capped on its own: capped together, a long city name crowded out the country.
    city, country = select_location(location_tags)
    if parts := [clean for part in (city, country) if part and (clean := _sanitize_field(part))]:
        metadata_lines.append(f"- Location: {', '.join(parts)}")

    if (gps_position := (gps_info or {}).get("position")) and (
        clean := _sanitize_field(gps_position)
    ):
        metadata_lines.append(f"- GPS: {_labeled_position(clean)}")

    metadata_lines.extend(_camera_lines(camera_info or {}))

    sections = [base_prompt.strip()]
    if metadata_lines:
        sections.append("Existing Metadata:\n" + "\n".join(metadata_lines))
    return "\n\n".join(sections)
