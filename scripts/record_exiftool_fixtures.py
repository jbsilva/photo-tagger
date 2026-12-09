#!/usr/bin/env python3
"""
Record what the real ExifTool answers to every read photo-tagger makes, for the tests to replay.

The unit tests stand ExifTool in with fakes, and a fake written by hand is shaped like what its
author expected: lists for every multi-value tag, say, where ExifTool gives one value as a plain
string. This script builds a few fixture photos with the real tool, runs each metadata reader on
them through a recording helper, and saves every call with the exact JSON ExifTool returned to
``tests/data/exiftool/recorded.json``. ``tests/test_recorded_exiftool.py`` replays it.

Run it again after a reader changes what it asks for (the replay test then fails with "no recorded
call"), or to record a newer ExifTool:

uv run poe record-exiftool-fixtures
"""

import json
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from exiftool import ExifToolHelper  # type: ignore[attr-defined]
from PIL import Image

from photo_tagger.fields import SHOWN_FIELDS
from photo_tagger.metadata import (
    iter_field_presence,
    read_caption_values,
    read_capture_times,
    read_field_sources,
    read_fields,
    read_image_context,
    read_keyword_sets,
    read_metadata_sources,
)


if TYPE_CHECKING:
    from collections.abc import Callable


OUTPUT = Path(__file__).parent.parent / "tests" / "data" / "exiftool" / "recorded.json"
# The template tags a copyright notice commonly reads, for the readers that take some.
FIELD_TAGS = ("EXIF:DateTimeOriginal", "XMP-dc:Creator")

# Each scenario: the photo the readers run on, and the tags each file is given first. A tag value
# that is a list is written as several values; a string, as one.
SCENARIOS: dict[str, dict[str, Any]] = {
    "jpeg_full": {
        "photo": "IMG.jpg",
        "files": {
            "IMG.jpg": {
                "EXIF:Make": "Camera",
                "EXIF:Model": "Model 1",
                "EXIF:DateTimeOriginal": "2024:06:01 18:30:00",
                "EXIF:GPSLatitude": "38.7",
                "EXIF:GPSLatitudeRef": "N",
                "EXIF:GPSLongitude": "9.1",
                "EXIF:GPSLongitudeRef": "W",
                "IPTC:Keywords": ["Beach", "2024"],
                "IPTC:City": "Lisbon",
                "IPTC:Country-PrimaryLocationName": "Portugal",
                "XMP-dc:Subject": ["Beach", "Sunset"],
                "XMP-lr:HierarchicalSubject": ["Animal|Bird|Osprey"],
                "XMP-dc:Title": "Osprey at sunset",
                "XMP-dc:Description": "An osprey over the beach.",
                "XMP-dc:Creator": "Ada Lovelace",
            },
        },
    },
    "jpeg_single_values": {
        "photo": "IMG.jpg",
        "files": {
            "IMG.jpg": {
                "IPTC:Keywords": "one",
                "XMP-dc:Subject": "solo",
                "XMP-lr:HierarchicalSubject": "Place|City",
            },
        },
    },
    "raw_with_sidecar": {
        "photo": "IMG.orf",
        "files": {
            "IMG.orf": {"XMP-dc:Subject": "InRaw", "XMP-dc:Title": "Raw title"},
            "IMG.xmp": {"XMP-dc:Subject": ["Side1", "Side2"], "XMP-dc:Title": "Sidecar title"},
        },
    },
}


class RecordingHelper:
    """Pass every read to a real ExifToolHelper, and keep what it was asked and what it said."""

    def __init__(self, real: ExifToolHelper, folder: Path) -> None:
        """Wrap *real*, for the scenario laid out in *folder*."""
        self._real = real
        self._folder = folder
        self.calls: list[dict[str, Any]] = []

    def get_tags(
        self,
        files: list[str],
        tags: list[str] | None,
        params: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Run the read, and record it with every path made relative to the scenario's folder."""
        result: list[dict[str, Any]] = self._real.get_tags(files=files, tags=tags, params=params)
        self.calls.append(
            {
                "files": [Path(name).name for name in files],
                "tags": list(tags or []),
                "params": list(params or []),
                "result": [
                    {**block, "SourceFile": Path(block["SourceFile"]).name} for block in result
                ],
            },
        )
        return result


def _make(folder: Path, files: dict[str, dict[str, Any]], et: ExifToolHelper) -> None:
    """Write each fixture file: a small JPEG (a RAW is a JPEG under a RAW name), then its tags."""
    for name, tags in files.items():
        path = folder / name
        if name.endswith(".xmp"):
            et.execute(*_assignments(tags), "-o", str(path))
            continue
        jpeg = path.with_suffix(".jpg")
        Image.new("RGB", (64, 48), (90, 120, 160)).save(jpeg, "JPEG")
        et.execute(*_assignments(tags), "-overwrite_original", str(jpeg))
        if jpeg != path:
            jpeg.rename(path)


def _assignments(tags: dict[str, Any]) -> list[str]:
    """Turn *tags* into ExifTool arguments, one per value of a list."""
    args: list[str] = []
    for tag, value in tags.items():
        values = value if isinstance(value, list) else [value]
        args.extend(f"-{tag}={item}" for item in values)
    return args


def _readers(photo: Path) -> list[Callable[[Any], object]]:
    """Every reader, ready to run on *photo* with a given helper."""
    return [
        lambda et: read_image_context(
            photo,
            et=et,
            include_content_hash=True,
            field_tags=FIELD_TAGS,
        ),
        lambda et: read_keyword_sets([photo], et=et),
        lambda et: read_caption_values(photo, et=et),
        lambda et: read_metadata_sources(photo, et=et),
        lambda et: read_capture_times([photo], et=et),
        lambda et: list(iter_field_presence([photo], et=et)),
        lambda et: read_field_sources([photo], FIELD_TAGS, et=et),
        lambda et: read_fields(photo, SHOWN_FIELDS, et=et),
    ]


def main() -> int:
    """Build each scenario, record every reader on it, and write the recording."""
    recorded: dict[str, Any] = {"scenarios": {}}
    with ExifToolHelper() as et, tempfile.TemporaryDirectory() as tmp:  # type: ignore[no-untyped-call]
        recorded["exiftool_version"] = et.version
        for name, scenario in SCENARIOS.items():
            folder = Path(tmp) / name
            folder.mkdir()
            _make(folder, scenario["files"], et)
            recorder = RecordingHelper(et, folder)
            for read in _readers(folder / scenario["photo"]):
                read(recorder)
            recorded["scenarios"][name] = {
                "photo": scenario["photo"],
                "files": sorted(scenario["files"]),
                "calls": recorder.calls,
            }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(recorded, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    sys.stdout.write(f"recorded {OUTPUT}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
