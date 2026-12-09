"""
Fakes for the seams the code offers, shared by the test files.

:class:`FakeExifTool` stands in for ExifTool behind the
:class:`~photo_tagger.metadata.exiftool_io.ExifToolLike` protocol. It answers each read with what
the real tool answered to the same read, as ``scripts/record_exiftool_fixtures.py`` recorded it, so
its values have the real shapes: a single keyword as a plain string, not a list.
"""

import json
from pathlib import Path
from typing import Any


RECORDING = Path(__file__).parent / "data" / "exiftool" / "recorded.json"


def recorded() -> dict[str, Any]:
    """Return the whole recording: the ExifTool version, and every scenario's calls."""
    data: dict[str, Any] = json.loads(RECORDING.read_text(encoding="utf-8"))
    return data


class FakeExifTool:
    """
    Replay the recorded answers of one scenario; refuse a read the recording does not hold.

    Writes are refused too: a test that writes uses the real tool or stubs the writer.
    """

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        """Answer from *calls*, each with the files, tags, and params it was asked."""
        self._calls = calls

    @classmethod
    def for_scenario(cls, name: str, folder: Path) -> tuple[Path, FakeExifTool]:
        """Lay out the scenario's files in *folder* (readers look for a sidecar on disk)."""
        scenario = recorded()["scenarios"][name]
        for file_name in scenario["files"]:
            (folder / file_name).write_bytes(b"")
        return folder / scenario["photo"], cls(scenario["calls"])

    def get_tags(
        self,
        files: list[str],
        tags: list[str] | None,
        params: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return what the real ExifTool answered to the same read, with these files' paths."""
        names = [Path(name).name for name in files]
        asked = (names, list(tags or []), list(params or []))
        for call in self._calls:
            if (call["files"], call["tags"], call["params"]) == asked:
                by_name = dict(zip(names, files, strict=True))
                return [
                    {**block, "SourceFile": by_name[block["SourceFile"]]}
                    for block in call["result"]
                ]
        msg = f"no recorded call for {asked}: run `uv run poe record-exiftool-fixtures`"
        raise AssertionError(msg)

    def get_metadata(self, files: list[str], params: list[str] | None = None) -> list[Any]:
        """Refuse: no reader asks for every tag, so nothing of the kind was recorded."""
        msg = f"FakeExifTool records no full read ({files}, {params})"
        raise AssertionError(msg)

    def set_tags(
        self,
        files: list[str],
        tags: dict[str, Any],
        params: list[str] | None = None,
    ) -> Any:  # noqa: ANN401 - mirrors pyexiftool's raw output.
        """Refuse: the fake replays reads only."""
        msg = f"FakeExifTool does not write ({files}, {tags}, {params})"
        raise AssertionError(msg)

    def execute(self, *params: str | bytes, raw_bytes: bool = False) -> Any:  # noqa: ANN401
        """Refuse: the fake replays reads only."""
        msg = f"FakeExifTool runs no command ({params}, raw_bytes={raw_bytes})"
        raise AssertionError(msg)
