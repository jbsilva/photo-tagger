"""
Property-based tests for the notice templates: the parser, the renderer, and the date formatter.

A template comes from the user's configuration, and a date comes from whatever a camera or an editor
wrote, so both are generated here instead of listed: the parser fails only with a FieldError,
escaped text survives as written, and the date formatter answers or says None.
"""

from datetime import datetime

from hypothesis import (
    assume,
    given,
    strategies as st,
)

from photo_tagger.errors import FieldError
from photo_tagger.templates import format_date, parse_template


# Text shaped like a template: braces, chains, quotes, the date "%", and the letters of the aliases
# and of a tag group, so a generated text now and then spells {year} or {EXIF:Artist}.
_TEMPLATE_ALPHABET = '{}|"%:!() ©-' + "year" + "artist" + "EXIF" + "AY"
template_texts = st.text(alphabet=_TEMPLATE_ALPHABET, max_size=40)
# The strftime codes a notice uses, plus literal text around them.
date_formats = st.lists(
    st.sampled_from(["%Y", "%y", "%m", "%d", "%H", "%M", "%S", "%B", "%b", "-", ".", " ", "(c) "]),
    min_size=1,
    max_size=5,
).map("".join)
# Camera dates: four-digit years only, as EXIF, XMP, and IPTC write them.
moments = st.datetimes(
    min_value=datetime(1000, 1, 1),  # noqa: DTZ001 - a camera date has no time zone.
    max_value=datetime(9999, 12, 31),  # noqa: DTZ001 - a camera date has no time zone.
)


def _escaped(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


@given(template_texts)
def test_the_parser_fails_only_with_a_field_error(text: str) -> None:
    """A malformed template names the flag in a FieldError; nothing else escapes the parser."""
    try:
        parse_template(text, flag="--copyright")
    except FieldError as exc:
        error = str(exc)
    else:
        return
    assert "--copyright" in error


@given(st.text())
def test_escaped_text_renders_as_written(text: str) -> None:
    """With every brace doubled, any text is plain text and comes back unchanged."""
    template = parse_template(_escaped(text), flag="--copyright")

    assert template.tags() == ()
    assert template.render({}, {}) == text


@given(st.text(), st.text())
def test_a_chain_that_ends_in_a_literal_always_renders(prefix: str, fallback: str) -> None:
    """A chain with a final literal has an answer on every photo, even one with no tags at all."""
    assume('"' not in fallback)
    template = parse_template(
        f'{_escaped(prefix)}{{EXIF:Artist|"{_escaped(fallback)}"}}',
        flag="--copyright",
    )

    expected = prefix + fallback if fallback else prefix.rstrip(" ").strip()

    assert template.render({}, {}) == expected


@given(st.text(), date_formats)
def test_the_date_formatter_answers_or_says_none(raw: str, fmt: str) -> None:
    """Whatever a tag holds, the formatter returns text or None; it never raises."""
    result = format_date(raw, fmt)

    assert result is None or isinstance(result, str)


@given(
    moments,
    date_formats,
    st.sampled_from(["%Y:%m:%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M"]),
    st.sampled_from(["", "Z", "+02:00", "-05:00", ".123", ".5+01:00"]),
)
def test_a_well_formed_date_formats_like_strftime(
    moment: datetime,
    fmt: str,
    layout: str,
    suffix: str,
) -> None:
    """EXIF and XMP layouts, with any fraction or offset after them, read as the same moment."""
    assume("%S" in layout or not suffix.startswith("."))  # A fraction follows the seconds.
    raw = moment.strftime(layout) + suffix
    expected = moment if "%S" in layout else moment.replace(second=0)

    assert format_date(raw, fmt) == expected.replace(microsecond=0).strftime(fmt)


@given(st.integers(min_value=1000, max_value=9999), st.sampled_from(["", ":00:00", "-00-00"]))
def test_a_date_with_only_a_year_still_gives_the_year(year: int, rest: str) -> None:
    """XMP may write only a year, and IPTC writes an unknown month and day as zeros."""
    assert format_date(f"{year}{rest}", "%Y") == str(year)
    assert format_date(f"{year}{rest}", "%d.%m.%Y") is None
