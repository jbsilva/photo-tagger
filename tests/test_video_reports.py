"""Tests for what the reports, the templates, and the prompt say about a video."""

import io
import json
from pathlib import Path

from photo_tagger.cli import reports as cli_reports
from photo_tagger.config import media_kind
from photo_tagger.csv_report import CSV_FIELDNAMES, ReportRow
from photo_tagger.pipeline import BatchTotals, ImageOutcome
from photo_tagger.pipeline.context import PhotoRecord
from photo_tagger.templates import parse_template


_TIMES = (0.5, 1.75, 3.0)


def test_the_media_columns_come_last() -> None:
    """A reader of the older columns finds each where it was."""
    assert CSV_FIELDNAMES[-3:] == ["error", "media", "frame_timestamps"]


def test_a_video_row_carries_its_frame_times() -> None:
    """Two decimals each, in the list separator of the other list columns."""
    row = ReportRow(media="video", frame_timestamps=list(_TIMES)).as_dict()

    assert row["media"] == "video"
    assert row["frame_timestamps"] == "0.50; 1.75; 3.00"


def test_the_outcome_says_photo_or_video() -> None:
    """The record knows the frame times; the extension says which kind of file it is."""
    record = PhotoRecord(frame_timestamps=_TIMES)

    video = record.outcome(Path("clip.MOV"), success=True, retry=False)
    photo = PhotoRecord().outcome(Path("IMG.jpg"), success=True, retry=False)

    assert (video.media, video.frame_timestamps) == ("video", list(_TIMES))
    assert (photo.media, photo.frame_timestamps) == ("photo", [])
    assert media_kind(Path("a.mp4")) == "video"


def test_the_json_line_and_the_csv_row_carry_the_media() -> None:
    """--json and --csv-file both say what each file was."""
    outcome = ImageOutcome(
        file=Path("clip.mp4"),
        success=True,
        from_cache=False,
        retry=False,
        title="T",
        description="D",
        keywords=[],
        input_tokens=0,
        output_tokens=0,
        total_tokens=0,
        seconds=0.0,
        media="video",
        frame_timestamps=list(_TIMES),
    )
    stream = io.StringIO()

    cli_reports.NDJSONEmitter(stream)(outcome)
    row = cli_reports.outcome_to_report_row(outcome)

    line = json.loads(stream.getvalue())
    assert (line["media"], line["frame_timestamps"]) == ("video", list(_TIMES))
    assert (row.media, row.frame_timestamps) == ("video", list(_TIMES))


def test_the_alert_says_files_when_the_batch_has_a_video() -> None:
    """The word photos would be wrong for a video."""
    assert cli_reports.alert_message(BatchTotals(total_files=3, videos=1, success=3)) == (
        "3 of 3 files tagged."
    )
    assert cli_reports.alert_message(BatchTotals(total_files=1, videos=1, success=1)) == (
        "1 of 1 file tagged."
    )


def test_year_fills_from_the_video_date() -> None:
    """{year} on a video reads its QuickTime date, the local one first."""
    template = parse_template("(c) {year}", flag="--copyright")
    values = {"QuickTime:CreationDate": "2023:12:31 23:30:00+01:00"}

    assert template.render(values, {}) == "(c) 2023"
    assert template.render({"QuickTime:CreateDate": "2024:01:01 00:30:00"}, {}) == "(c) 2024"
