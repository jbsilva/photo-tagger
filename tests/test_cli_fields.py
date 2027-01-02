"""Tests for the show and set commands."""

import contextlib
import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from cli_helpers import _make_jpeg, _missing_exiftool, _run_app, _taken

from photo_tagger.cli import (
    app as main_module,
    fields as cli_fields,
)
from photo_tagger.errors import DiscoveryError
from photo_tagger.metadata import (
    SOURCE_SIDECAR,
    FieldReading,
    FieldSources,
    PhotoChanges,
    PhotoWrite,
    WritePolicy,
)
from photo_tagger.metadata.exiftool_io import ExifToolStoppedError, ExifToolTooOldError
from photo_tagger.metadata.undo import UndoJournal, read_journal
from photo_tagger.metadata.write_plan import WriteTarget


@pytest.fixture(autouse=True)
def _no_real_exiftool_in_show_and_set(monkeypatch: pytest.MonkeyPatch) -> None:
    """Give ``show`` and ``set`` a fake ExifTool: their tests fake each read and write anyway."""
    monkeypatch.setattr(
        cli_fields,
        "managed_helper",
        lambda _et: contextlib.nullcontext(MagicMock()),
    )


def test_show_prints_the_curated_fields_with_their_tags(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The table names the value and the ExifTool tag behind it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    readings = [
        FieldReading(label="Creator", value="Ada Lovelace", tag="XMP:Creator", source="image file"),
    ]

    with patch.object(cli_fields, "read_fields", return_value=(readings, None)):
        _run_app(["show", "--input", str(image)])

    out = capsys.readouterr().out
    assert "Ada Lovelace" in out
    assert "XMP:Creator" in out


def test_show_marks_a_value_that_lives_in_the_sidecar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Which file answers is part of the report, because a catalog reads the sidecar."""
    image = _make_jpeg(tmp_path / "img.cr3")
    readings = [
        FieldReading(
            label="Title",
            value="From the sidecar",
            tag="XMP:Title",
            source=SOURCE_SIDECAR,
        ),
    ]

    with patch.object(cli_fields, "read_fields", return_value=(readings, None)):
        _run_app(["show", "--input", str(image)])

    assert "sidecar" in capsys.readouterr().out


def test_show_json_emits_one_parseable_line_per_photo(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--json is a stream a pipe can read: one object per photo, never wrapped by the console."""
    image = _make_jpeg(tmp_path / "img.cr3")
    readings = [
        FieldReading(
            label="Copyright",
            value="© 2019 Ada Lovelace, All rights reserved, and then some more text to be sure",
            tag="XMP:Rights",
            source="image file",
        ),
    ]

    with patch.object(cli_fields, "read_fields", return_value=(readings, None)):
        _run_app(["show", "--input", str(image), "--json"])

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1
    payload = json.loads(lines[0])
    assert payload["file"] == str(image.resolve())
    assert payload["fields"][0]["tag"] == "XMP:Rights"


def test_show_json_goes_on_after_a_file_name_that_is_not_utf8(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Such a name ended the command with a traceback, and the photos after it were not shown."""
    odd, fine = tmp_path / "photo-\udce9.jpg", tmp_path / "fine.jpg"
    with (
        patch.object(cli_fields, "discover_batch", return_value=MagicMock(files=[odd, fine])),
        patch.object(cli_fields, "read_fields", return_value=([], None)),
    ):
        _run_app(["show", "--input", str(tmp_path), "--json"])

    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [line["file"] for line in lines] == [str(odd), str(fine)]


def test_show_reports_a_photo_with_no_metadata(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Nothing found is said plainly, rather than printing an empty table."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with patch.object(cli_fields, "read_fields", return_value=([], None)):
        _run_app(["show", "--input", str(image)])

    assert "no metadata" in capsys.readouterr().out


@pytest.mark.parametrize("flags", [[], ["--all"]])
def test_show_reports_a_photo_it_cannot_read_and_goes_on(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    """A damaged file printed "no metadata" with exit 0, as a photo that was never tagged does."""
    damaged, healthy = _make_jpeg(tmp_path / "a.jpg"), _make_jpeg(tmp_path / "b.jpg")
    problem = "a.xmp: XMP format error"
    readings = [FieldReading(label="Title", value="Osprey", tag="XMP:Title", source="image file")]
    fields = {damaged: ([], problem), healthy: (readings, None)}
    dumps = {damaged: ({}, problem), healthy: ({str(healthy): {"XMP:Title": "Osprey"}}, None)}

    with (
        patch.object(cli_fields, "read_fields", side_effect=lambda path, *_a, **_k: fields[path]),
        patch.object(cli_fields, "read_all_tags", side_effect=lambda path, **_k: dumps[path]),
    ):
        with pytest.raises(SystemExit) as table:
            main_module.app(["show", "--input", str(damaged), "--input", str(healthy), *flags])
        printed = capsys.readouterr()
        with pytest.raises(SystemExit) as stream:
            main_module.app(
                ["show", "--input", str(damaged), "--input", str(healthy), "--json", *flags],
            )
        lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert table.value.code == stream.value.code == 1
    assert "no metadata" not in printed.out
    assert "Osprey" in printed.out
    assert f"{damaged}: {problem}" in printed.err
    assert [line.get("error") for line in lines] == [problem, None]


def test_show_all_dumps_every_tag_per_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--all groups by the file each tag came from, photo and sidecar alike."""
    image = _make_jpeg(tmp_path / "img.cr3")
    dump = {str(image): {"EXIF:Artist": "Ada"}, str(tmp_path / "img.xmp"): {"XMP:Creator": "Ada"}}

    with patch.object(cli_fields, "read_all_tags", return_value=(dump, None)):
        _run_app(["show", "--input", str(image), "--all"])

    out = capsys.readouterr().out
    assert "EXIF:Artist" in out
    assert "XMP:Creator" in out


def test_show_exits_1_when_nothing_matches(tmp_path: Path) -> None:
    """An empty folder is exit 1 with discovery's own message, so a script notices."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["show", "--input", str(tmp_path)])
    assert exit_info.value.code == 1


def _photo_write(written: list[Any], *, saved: bool = True) -> PhotoWrite:
    """Return what write_photo reports for a photo that took every tag asked for."""
    return PhotoWrite(saved, written, PhotoChanges(extra={"XMP-dc:Creator": "Ada"}))


def test_set_writes_the_copyright_fields_dated_per_photo(tmp_path: Path) -> None:
    """The year comes from each photo, so one command stamps a decade of shoots correctly."""
    old = _make_jpeg(tmp_path / "old.cr3")
    new = _make_jpeg(tmp_path / "new.cr3")
    written: dict[Path, dict[str, str]] = {}

    def fake_write(
        image: Path,
        changes: PhotoChanges,
        *_args: object,
        **_kwargs: object,
    ) -> PhotoWrite:
        written[image] = dict(changes.extra)
        return _photo_write([])

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={old: _taken(2011), new: _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo", side_effect=fake_write),
    ):
        _run_app(
            [
                "set",
                "--input",
                str(old),
                "--input",
                str(new),
                "--artist",
                "Ada Lovelace",
                "--copyright",
                "Copyright (c) {year} {artist}, All rights reserved",
                "--rights",
                "© {year} {artist}, All rights reserved",
                "--marked",
            ],
        )

    assert written[old]["EXIF:Copyright"] == "Copyright (c) 2011 Ada Lovelace, All rights reserved"
    assert written[new]["XMP-dc:Rights-x-default"] == "© 2025 Ada Lovelace, All rights reserved"
    assert written[new]["XMP-dc:Creator"] == "Ada Lovelace"
    assert written[new]["XMP-xmpRights:Marked"] == "True"


def test_set_passes_the_sidecar_overrides_to_the_writer(tmp_path: Path) -> None:
    """`set` stamps a DNG the same place `tag` would, or Lightroom sees half the metadata."""
    image = _make_jpeg(tmp_path / "img.dng")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(
            ["set", "--input", str(image), "--artist", "Ada", "--sidecar-override", "dng=photo"],
        )

    assert write.call_args.args[2].sidecar_overrides == {".dng": "photo"}


def _recording_write(*results: object) -> Any:  # noqa: ANN401 - a mock side effect.
    """
    Stand in for write_photo: give back *results* in turn, recording each target.

    The real function records each file in the journal it is given, under that file's lock.
    """
    queue = list(results)

    def fake(
        image: Path,
        _changes: PhotoChanges,
        policy: WritePolicy,
        **kwargs: Any,  # noqa: ANN401 - the writer's run helpers.
    ) -> PhotoWrite:
        result = queue.pop(0)
        if isinstance(result, BaseException) or result is KeyboardInterrupt:
            raise result  # type: ignore[misc]
        ok, targets = result  # type: ignore[misc, ty:not-iterable]
        if (journal := kwargs.get("journal")) is not None:
            journal.record_writes(image, targets, backup=policy.backup)
        return _photo_write(targets, saved=ok)

    return fake


def test_set_records_its_writes_for_undo(tmp_path: Path) -> None:
    """A run that went to the wrong folder is one `photo-tagger undo` away."""
    image = _make_jpeg(tmp_path / "img.cr3")
    target = WriteTarget(path=tmp_path / "img.xmp", use_sidecar=True, existed=False)
    target.path.write_text("xmp")  # what the stubbed write would have created
    journal = UndoJournal(tmp_path / "run.jsonl")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(
            cli_fields,
            "write_photo",
            side_effect=_recording_write((True, [target])),
        ),
        patch.object(cli_fields, "open_journal", return_value=journal),
    ):
        _run_app(["set", "--input", str(image), "--artist", "Ada"])

    assert [record.created for record in read_journal(journal.path)] == [True]


def test_a_stopped_set_says_what_it_wrote_and_where_undo_finds_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Ctrl-C left a traceback and no count, though the first photos were already written."""
    first, second = _make_jpeg(tmp_path / "a.cr3"), _make_jpeg(tmp_path / "b.cr3")
    target = WriteTarget(path=tmp_path / "a.xmp", use_sidecar=True, existed=False)
    target.path.write_text("xmp")
    journal = UndoJournal(tmp_path / "run.jsonl")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={first.resolve(): _taken(2025), second.resolve(): _taken(2025)},
        ),
        patch.object(
            cli_fields,
            "write_photo",
            side_effect=_recording_write((True, [target]), KeyboardInterrupt),
        ),
        patch.object(cli_fields, "open_journal", return_value=journal),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "-i", str(first), "-i", str(second), "--artist", "Ada"])

    out = capsys.readouterr()
    assert exit_info.value.code == 130  # noqa: PLR2004 - the shell's code for a Ctrl-C
    assert "Wrote 1 of 2 photo(s)" in out.out
    assert str(journal.path) in out.out.replace("\n", "")
    assert "Stopped" in out.err


def _cannot_read(
    paths: list[Path],
    _tags: object,
    *,
    unreadable: dict[Path, str],
    **_kwargs: object,
) -> dict[Path, FieldSources]:
    """Stand in for read_field_sources when every photo has a sidecar that does not parse."""
    unreadable.update(dict.fromkeys(paths, "img.xmp: format error"))
    return {}


def test_set_dry_run_refuses_a_photo_whose_notice_cannot_be_read(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The preview read loosely, and showed a write over a notice the real run refuses to touch."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with (
        patch.object(cli_fields, "read_field_sources", side_effect=_cannot_read),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--artist", "Ada", "--dry-run"])

    assert exit_info.value.code == 1
    assert "format error" in capsys.readouterr().err


def test_set_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """--dry-run prints the tags each photo would get and opens nothing for writing."""
    image = _make_jpeg(tmp_path / "img.cr3")

    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo") as write,
    ):
        _run_app(["set", "--input", str(image), "--dry-run", "--copyright", "(c) {year} Ada"])

    assert "(c) 2025 Ada" in capsys.readouterr().out
    write.assert_not_called()


@pytest.mark.parametrize(("flags", "noted"), [([], False), (["--embed-in-photo"], True)])
def test_set_says_that_videos_get_sidecars_when_photos_are_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    noted: bool,  # noqa: FBT001 - a parametrized expectation.
) -> None:
    """A mode that writes into files still leaves videos alone, and the console says so once."""
    clips = [tmp_path / "a.mp4", tmp_path / "b.mov"]
    for clip in clips:
        clip.write_bytes(b"clip")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={clip.resolve(): _taken(2025) for clip in clips},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([object()])) as write,
    ):
        _run_app(["set", *[f"--input={clip}" for clip in clips], *flags, "--artist", "Ada"])

    assert write.call_count == len(clips)
    assert capsys.readouterr().err.count("Videos get an XMP sidecar") == int(noted)


def test_set_does_not_ask_for_a_flag_the_user_passed_when_only_videos_are_given(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--embed-in-photo cannot put EXIF in a video, so the refusal says what can."""
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"clip")
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(
            ["set", "--input", str(clip), "--embed-in-photo", "--set", "EXIF:Artist=Ada"],
        )

    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert "only ever gets a sidecar" in err
    assert "--embed-in-photo" not in err


def test_set_exits_1_when_no_field_was_asked_for(tmp_path: Path) -> None:
    """A `set` with nothing to set is a mistake worth reporting, not a silent no-op."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["set", "--input", str(image)])
    assert exit_info.value.code == 1


def test_set_refuses_exif_tags_that_only_sidecars_would_get(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """EXIF in a sidecar-only run would fail on every photo, so it stops first and says why."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with (
        patch.object(cli_fields, "write_photo") as write,
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--set", "EXIF:Copyright=(c) Ada"])

    assert exit_info.value.code == 1
    assert "--embed-in-photo" in capsys.readouterr().err
    write.assert_not_called()


@pytest.mark.parametrize("flags", [[], ["--dry-run"]])
def test_set_says_what_a_sidecar_leaves_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
) -> None:
    """The EXIF tag went missing in silence, and a deleted place was still in the photo."""
    image = _make_jpeg(tmp_path / "img.jpg")
    tags = ["EXIF:UserComment=hi", "XMP-dc:Rights=R", "XMP-iptcCore:Location="]
    with patch.object(cli_fields, "write_photo", return_value=_photo_write([])):
        _run_app(["set", "--input", str(image), *flags, *(f"--set={tag}" for tag in tags)])

    said = capsys.readouterr().err
    assert "cannot hold EXIF:UserComment, so" in said
    assert "holds XMP-iptcCore:Location, it is still there" in said
    assert "--embed-in-photo" in said


@pytest.mark.parametrize(
    ("name", "flags", "advice"),
    [
        ("clip.mp4", ["--videos"], "A video only ever gets a sidecar"),
        (
            "img.jpg",
            ["--embed-in-photo", "--sidecar-override", "jpg=sidecar"],
            "--sidecar-override jpg=photo",
        ),
    ],
)
def test_set_gives_advice_that_works_for_the_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    name: str,
    flags: list[str],
    advice: str,
) -> None:
    """A video was passed over in silence, and an override wins over --embed-in-photo."""
    image = _make_jpeg(tmp_path / name)
    tags = ["EXIF:UserComment=", "XMP-dc:Rights=R"]
    with patch.object(cli_fields, "write_photo", return_value=_photo_write([])):
        _run_app(["set", "--input", str(image), *flags, *(f"--set={tag}" for tag in tags)])

    said = capsys.readouterr().err
    assert "cannot hold EXIF:UserComment, so" in said
    assert advice in said
    assert "still there" not in said  # the sidecar never gets that delete


def test_set_names_each_file_type_when_one_is_forced_into_a_sidecar(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The advice covered the JPEG alone, and the DNG beside it still got only a sidecar."""
    images = [_make_jpeg(tmp_path / name) for name in ("a.jpg", "b.dng")]
    paths = [*("-i", str(image)) for image in images]
    tags = ["--set=EXIF:UserComment=hi", "--set=XMP-dc:Rights=R"]
    with patch.object(cli_fields, "write_photo", return_value=_photo_write([])):
        _run_app(["set", *paths, "--sidecar-override", "jpg=sidecar", *tags])

    said = " ".join(capsys.readouterr().err.split())
    assert "--sidecar-override dng=photo --sidecar-override jpg=photo" in said


def test_the_preview_lists_no_tag_that_the_sidecar_cannot_hold(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The table showed the EXIF tag right after the note that it is left out."""
    image = _make_jpeg(tmp_path / "img.jpg")
    _run_app(
        [
            "set",
            "-i",
            str(image),
            "--dry-run",
            "--set=EXIF:UserComment=hi",
            "--set=XMP-dc:Rights=R",
        ],
    )
    table = capsys.readouterr().out
    assert "XMP-dc:Rights" in table
    assert "UserComment" not in table


def test_set_into_the_photo_leaves_nothing_out(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every tag reaches the photo itself, so there is nothing to warn of."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with patch.object(cli_fields, "write_photo", return_value=_photo_write([])):
        _run_app(
            [
                "set",
                "-i",
                str(image),
                "--embed-in-photo",
                "--set=EXIF:UserComment=",
                "--set=Title=T",
            ],
        )
    assert capsys.readouterr().err == ""


def test_set_lets_exif_tags_through_when_the_photo_is_written(tmp_path: Path) -> None:
    """With the photo among the targets, the same EXIF tag has somewhere to go."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write:
        _run_app(
            ["set", "--input", str(image), "--embed-in-photo", "--set", "EXIF:Copyright=(c) Ada"],
        )
    write.assert_called_once()


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        ([object()], "Wrote 1 of 1"),
        ([], "1 photo(s) already held these values; nothing was written."),
    ],
)
def test_set_counts_a_photo_that_held_the_values_apart_from_a_written_one(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    written: list[object],
    expected: str,
) -> None:
    """A save that touched no file is no write: the tally would claim a change undo cannot see."""
    image = _make_jpeg(tmp_path / "img.jpg")
    with (
        patch.object(cli_fields, "write_photo", return_value=_photo_write(written)),
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["set", "--input", str(image), "--set", "XMP-dc:Creator=Ada"])

    assert stopped.value.code in {0, None}
    assert expected in capsys.readouterr().out


def test_set_exits_1_on_a_template_it_cannot_fill(tmp_path: Path) -> None:
    """A typo in the notice stops the run before the first photo is touched."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(cli_fields, "write_photo") as write,
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--copyright", "(c) {shot_at}"])
    assert exit_info.value.code == 1
    write.assert_not_called()


def test_set_exits_1_when_a_write_fails(tmp_path: Path) -> None:
    """A failed write is exit 1, so a scripted stamp does not report success it did not have."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): _taken(2025)},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([], saved=False)),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["set", "--input", str(image), "--artist", "Ada"])
    assert exit_info.value.code == 1


def test_set_says_how_many_photos_got_no_notice(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """{year!} on an undated photo writes no notice, and the summary says so."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): FieldSources()},
        ),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(["set", "--input", str(image), "--artist", "Ada", "--copyright", "(c) {year!}"])

    assert "EXIF:Copyright" not in write.call_args.args[1].extra
    assert "1 photo(s) got no notice" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--no-preserve-copyright"], "(c) 2025 Ada")],
)
def test_set_keeps_a_notice_unless_told_to_replace_it(
    tmp_path: Path,
    flag: list[str],
    expected: str | None,
) -> None:
    """A photo with a notice keeps it by default, and --no-preserve-copyright replaces it."""
    image = _make_jpeg(tmp_path / "img.cr3")
    values = _taken(2025, EXIF_Copyright="(c) 2011 Ada")
    with (
        patch.object(cli_fields, "read_field_sources", return_value={image.resolve(): values}),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(["set", "--input", str(image), "--copyright", "(c) {year} Ada", *flag])

    extra: dict[str, str] = write.call_args.args[1].extra if write.call_args else {}
    assert extra.get("EXIF:Copyright") == expected


def test_set_counts_a_photo_that_keeps_everything_as_kept_not_failed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A second `set` over a stamped folder writes nothing and still exits 0."""
    image = _make_jpeg(tmp_path / "img.cr3")
    values = FieldSources(sidecar={"XMP:Rights": "(c) 2011 Ada", "XMP:Creator": "Ada"})
    with (
        patch.object(cli_fields, "read_field_sources", return_value={image.resolve(): values}),
        patch.object(cli_fields, "write_photo") as write,
    ):
        _run_app(["set", "--input", str(image), "--artist", "Ada", "--copyright", "(c) {year}"])

    write.assert_not_called()
    out = capsys.readouterr().out
    assert "Wrote 0 of 1" in out
    assert "1 photo(s) already carried everything asked for" in out


def test_set_does_not_count_a_skipped_photo_as_kept(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """{year!} on an undated photo with nothing else to write is skipped, not kept."""
    image = _make_jpeg(tmp_path / "img.cr3")
    with (
        patch.object(
            cli_fields,
            "read_field_sources",
            return_value={image.resolve(): FieldSources()},
        ),
        patch.object(cli_fields, "write_photo") as write,
    ):
        _run_app(["set", "--input", str(image), "--copyright", "(c) {year!}"])

    write.assert_not_called()
    out = capsys.readouterr().out
    assert "already carried" not in out
    assert "1 photo(s) got no notice" in out


@pytest.mark.parametrize(
    ("flag", "expected"),
    [([], None), (["--no-preserve-copyright-from-photo"], "(c) 2025 Ada")],
)
def test_set_keeps_a_notice_in_the_photo_unless_told_to_check_only_the_sidecar(
    tmp_path: Path,
    flag: list[str],
    expected: str | None,
) -> None:
    """A sidecar save keeps a notice the photo carries; the opt-out looks at the sidecar alone."""
    image = _make_jpeg(tmp_path / "img.cr3")
    values = FieldSources(
        image={"EXIF:DateTimeOriginal": "2025:05:04 10:00:00", "EXIF:Copyright": "(c) 2011 Ada"},
    )
    with (
        patch.object(cli_fields, "read_field_sources", return_value={image.resolve(): values}),
        patch.object(cli_fields, "write_photo", return_value=_photo_write([])) as write,
    ):
        _run_app(["set", "--input", str(image), "--copyright", "(c) {year} Ada", *flag])

    extra: dict[str, str] = write.call_args.args[1].extra if write.call_args else {}
    assert extra.get("XMP-dc:Rights-x-default") == expected


def test_show_all_json_emits_the_raw_tag_dump(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--all --json hands over everything ExifTool reported, keyed by file."""
    image = _make_jpeg(tmp_path / "img.cr3")
    dump = {str(image): {"EXIF:Artist": "Ada"}}

    with patch.object(cli_fields, "read_all_tags", return_value=(dump, None)):
        _run_app(["show", "--input", str(image), "--all", "--json"])

    payload = json.loads(capsys.readouterr().out)
    assert payload["tags"][str(image)]["EXIF:Artist"] == "Ada"


@pytest.mark.parametrize("command", ["show", "set"])
def test_read_and_write_commands_report_an_unusable_input(tmp_path: Path, command: str) -> None:
    """Discovery failing is exit 1 with the reason, not a traceback."""
    image = _make_jpeg(tmp_path / "img.cr3")
    args = [command, "--input", str(image)]
    if command == "set":
        args += ["--artist", "Ada"]

    with (
        patch.object(cli_fields, "discover_batch", side_effect=DiscoveryError("unreadable")),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(args)

    assert exit_info.value.code == 1


def test_set_exits_1_when_no_photo_matches(tmp_path: Path) -> None:
    """Asking to credit an empty folder is exit 1, not a silent success."""
    with pytest.raises(SystemExit) as exit_info:
        main_module.app(["set", "--input", str(tmp_path), "--artist", "Ada"])
    assert exit_info.value.code == 1


def test_a_typed_embed_in_photo_beats_a_saved_sidecar_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The GUI saves a mode on every save; a shorthand typed on the command line still wins."""
    config = tmp_path / "config.toml"
    config.write_text('[output]\nsidecar_mode = "all"\n', encoding="utf-8")
    monkeypatch.setenv("PHOTO_TAGGER_CONFIG", str(config))
    image = _make_jpeg(tmp_path / "img.jpg")
    seen: list[str] = []

    def fake_write(
        _image: Path,
        _changes: PhotoChanges,
        policy: WritePolicy,
        **_kwargs: object,
    ) -> PhotoWrite:
        seen.append(policy.sidecar_mode)
        return _photo_write([])

    with (
        # The fake ExifTool returns no block, which a strict read now reports as unreadable.
        patch.object(cli_fields, "read_field_sources", return_value={image: FieldSources()}),
        patch.object(cli_fields, "write_photo", side_effect=fake_write),
    ):
        _run_app(["set", "--input", str(image), "--embed-in-photo", "--artist", "Ada"])

    assert seen == ["none"]


@pytest.mark.parametrize(
    "command",
    [
        ["show"],
        ["set", "--artist", "Ada"],
        ["set", "--artist", "Ada", "--dry-run"],
    ],
)
def test_show_and_set_name_a_missing_exiftool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
) -> None:
    """No ExifTool ends the command with exit 1 and says so, instead of a traceback."""
    image = _make_jpeg(tmp_path / "img.jpg")
    monkeypatch.setattr(cli_fields, "managed_helper", _missing_exiftool)

    with pytest.raises(SystemExit) as exit_info:
        main_module.app([*command, "--input", str(image)])

    assert exit_info.value.code == 1
    assert "ExifTool not found" in capsys.readouterr().err


@pytest.mark.parametrize(
    "problem",
    [
        # Ubuntu 24.04 ships 12.76, and a broken Perl install starts ExifTool and stops at once.
        ExifToolTooOldError("ExifTool 12.76 is too old"),
        ExifToolStoppedError("ExifTool does not run"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        ["show"],
        ["set", "--artist", "Ada"],
        ["set", "--artist", "Ada", "--dry-run"],
        ["vocabulary", "--output", "keywords.txt"],
    ],
)
def test_a_command_names_an_exiftool_it_cannot_use(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: list[str],
    problem: Exception,
) -> None:
    """An ExifTool that cannot do the job ended these with a traceback and a crash report."""
    image = _make_jpeg(tmp_path / "img.jpg")
    monkeypatch.chdir(tmp_path)

    def unusable(_et: object) -> Any:  # noqa: ANN401 - stands in for managed_helper.
        raise problem

    monkeypatch.setattr(cli_fields, "managed_helper", unusable)
    monkeypatch.setattr("photo_tagger.vocabulary.build.managed_helper", unusable)

    with pytest.raises(SystemExit) as exit_info:
        main_module.app([*command, "--input", str(image)])

    assert exit_info.value.code == 1
    assert str(problem) in " ".join(capsys.readouterr().err.split())


def test_show_names_a_vanished_photo_rather_than_exiftool(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A photo deleted mid-run is reported as itself, not as a missing ExifTool."""
    image = _make_jpeg(tmp_path / "img.jpg")
    gone = FileNotFoundError(2, "No such file or directory", str(image))

    with (
        patch.object(cli_fields, "read_fields", side_effect=gone),
        pytest.raises(SystemExit) as exit_info,
    ):
        main_module.app(["show", "--input", str(image)])

    out = capsys.readouterr().err
    assert exit_info.value.code == 1
    assert "ExifTool not found" not in out
    assert "File not found" in out


def test_a_configured_exiftool_that_is_not_there_counts_as_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Starting a configured binary that does not exist names that binary, not a photo."""
    monkeypatch.setenv("PHOTO_TAGGER_EXIFTOOL", "/opt/tools/et-13")
    # What starting it names: the path made absolute, which adds a drive on Windows.
    started = str(Path("/opt/tools/et-13").absolute())
    exc = FileNotFoundError(2, "No such file or directory", started)

    assert cli_fields._names_exiftool(exc) is True  # noqa: SLF001 - the rule under test.
    assert (
        cli_fields._names_exiftool(  # noqa: SLF001 - the rule under test.
            FileNotFoundError(2, "No such file or directory", "/photos/a.jpg"),
        )
        is False
    )


def test_set_writes_nothing_when_it_cannot_read_what_to_preserve(tmp_path: Path) -> None:
    """
    A failed read gave every photo empty sources, so --preserve-copyright saw nothing to keep.

    The write then replaced the notices it was asked to protect.
    """
    image = _make_jpeg(tmp_path / "img.jpg")
    with (
        patch.object(cli_fields, "read_field_sources", side_effect=_cannot_read),
        patch.object(cli_fields, "write_photo") as write,
        pytest.raises(SystemExit) as stopped,
    ):
        main_module.app(["set", "--input", str(image), "--copyright", "(c) {year} Ada"])
    write.assert_not_called()
    assert stopped.value.code == 1
