"""Tests for the copyright fields as the window previews them before a save."""

from gui_state_helpers import _EMBEDDED, _SIDECAR, _copyright_options, _taken

from photo_tagger.fields import ExtraFields
from photo_tagger.gui_state.copyright import (
    ascii_warning,
    build_copyright_fields,
    capture_year,
    copyright_summary,
    field_tags_to_read,
    keeps_copyright,
    planned_copyright,
)
from photo_tagger.metadata import FieldSources


def test_build_copyright_fields_reports_a_template_it_cannot_fill() -> None:
    """The dialog gets the reason as text, rather than an exception out of a Qt slot."""
    fields, error = build_copyright_fields(
        artist="",
        notice="Copyright (c) {year} {shot_at}",
        rights="",
        marked=None,
    )
    assert fields is None
    assert "{shot_at}" in error


def test_build_copyright_fields_carries_the_preserve_choice() -> None:
    """The dialog's checkbox decides whether a save replaces what a photo has."""
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="",
        rights="",
        marked=None,
        preserve=False,
    )
    assert fields is not None
    assert not fields.preserve


def test_build_copyright_fields_trims_what_was_typed() -> None:
    """Stray spaces around a name are not part of the credit."""
    fields, error = build_copyright_fields(
        artist="  Ada Lovelace  ",
        notice="",
        rights="",
        marked=None,
    )
    assert error == ""
    assert fields is not None
    assert fields.resolve({})["EXIF:Artist"] == "Ada Lovelace"


def test_build_copyright_fields_keeps_config_only_assignments() -> None:
    """set_tags has no dialog row, so the window carries it through from the config file."""
    options = _copyright_options(assignments=["XMP-xmpRights:WebStatement=https://x.test/terms"])
    assert options.extra_fields is not None
    resolved = options.extra_fields.resolve({})
    assert resolved["XMP-xmpRights:WebStatement"] == "https://x.test/terms"


def test_copyright_summary_lists_every_tag_for_a_real_year() -> None:
    """The preview is what tells the user their {year} template came out right."""
    options = _copyright_options()
    summary = copyright_summary(options.extra_fields, 2019)
    assert "2019" in summary
    assert "EXIF:Copyright = Copyright (c) 2019 Ada Lovelace" in summary
    assert "XMP-xmpRights:Marked = True" in summary


def test_planned_copyright_shows_the_xmp_wording_for_the_photo() -> None:
    """The detail pane compares this with the file's notice, which is read XMP first."""
    fields = ExtraFields(notice="(c) {year} Ada", rights="© {year} Ada")
    assert planned_copyright(fields, _taken(2019), _EMBEDDED) == "© 2019 Ada"
    assert (
        planned_copyright(ExtraFields(notice="(c) {year} Ada"), _taken(2019), _EMBEDDED)
        == "(c) 2019 Ada"
    )


def test_planned_copyright_is_none_without_a_notice() -> None:
    """No settings, or a name alone, put no notice on the photo."""
    assert planned_copyright(None, _taken(2019), _EMBEDDED) is None
    assert planned_copyright(ExtraFields(), _taken(2019), _EMBEDDED) is None
    assert planned_copyright(ExtraFields(artist="Ada Lovelace"), _taken(2019), _EMBEDDED) is None


def test_keeps_copyright_when_the_photo_has_a_notice_and_preserve_is_on() -> None:
    """The detail pane says the notice stays, instead of showing one that is never written."""
    fields = ExtraFields(notice="(c) {year} Ada")
    has_one = FieldSources(image={"XMP:Rights": "(c) 2011 Grace"})
    assert keeps_copyright(fields, has_one, _EMBEDDED)
    assert planned_copyright(fields, has_one, _EMBEDDED) is None
    assert keeps_copyright(ExtraFields(marked=True), has_one, _EMBEDDED)
    assert not keeps_copyright(fields, FieldSources(), _EMBEDDED)
    assert not keeps_copyright(ExtraFields(notice="(c)", preserve=False), has_one, _EMBEDDED)
    assert not keeps_copyright(ExtraFields(artist="Ada"), has_one, _EMBEDDED)
    assert not keeps_copyright(None, has_one, _EMBEDDED)


def test_keeps_copyright_checks_the_photo_for_a_sidecar_save_unless_opted_out() -> None:
    """By default sidecar saves also preserve embedded photo notices; setting off checks sidecar."""
    fields = ExtraFields(notice="(c) {year} Ada")
    sidecar_only = ExtraFields(notice="(c) {year} Ada", preserve_from_photo=False)
    in_photo = FieldSources(image={"XMP:Rights": "(c) 2011 Grace"})
    in_sidecar = FieldSources(sidecar={"XMP:Rights": "(c) 2011 Grace"})
    assert keeps_copyright(fields, in_photo, _SIDECAR)
    assert not keeps_copyright(sidecar_only, in_photo, _SIDECAR)
    assert not keeps_copyright(fields, in_sidecar, _EMBEDDED)
    assert keeps_copyright(fields, in_sidecar, _SIDECAR)
    assert keeps_copyright(sidecar_only, in_sidecar, _SIDECAR)


def test_capture_year_reads_the_first_usable_date() -> None:
    """The preview year follows the same chain as {year}, and nothing else."""
    shot_in = 2011
    values = {"EXIF:DateTimeOriginal": "0000:00:00", "IPTC:DateCreated": str(shot_in)}
    assert capture_year(FieldSources(sidecar=values)) == shot_in
    assert capture_year(FieldSources(image={"File:FileModifyDate": "2025:01:01"})) is None


def test_field_tags_to_read_covers_the_defaults_and_the_templates() -> None:
    """The load reads what the default chains need, and what a custom template names."""
    tags = field_tags_to_read(ExtraFields(notice="{EXIF:Model}"))
    assert "EXIF:DateTimeOriginal" in tags
    assert "XMP:Rights" in tags
    assert "EXIF:Model" in tags
    assert field_tags_to_read(None) == field_tags_to_read(ExtraFields())


def test_copyright_summary_says_when_nothing_is_written() -> None:
    """An empty dialog explains itself instead of showing an empty preview."""
    assert "Nothing is written" in copyright_summary(None, 2025)
    assert "Nothing is written" in copyright_summary(ExtraFields(), 2025)


def test_ascii_warning_flags_a_notice_exif_cannot_promise() -> None:
    """A © in the notice rides in a field EXIF types as ASCII, and the preview says so."""
    fields, _error = build_copyright_fields(
        artist="José",
        notice="Copyright © {year} {artist}",
        rights="",
        marked=None,
    )
    warning = ascii_warning(fields, 2025)
    assert "EXIF:Artist, EXIF:Copyright" in warning
    assert "Exif 3.0" in warning
    # The tag list itself stays a plain list of what gets written.
    assert "Exif 3.0" not in copyright_summary(fields, 2025)


def test_ascii_warning_stays_quiet_for_a_plain_notice() -> None:
    """A © in XMP alone is correct there, so nothing is flagged."""
    fields, _error = build_copyright_fields(
        artist="Ada",
        notice="Copyright (c) {year} {artist}",
        rights="© {year} {artist}",
        marked=None,
    )
    assert "Exif 3.0" not in copyright_summary(fields, 2025)
