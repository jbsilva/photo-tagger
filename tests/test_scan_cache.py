"""Tests for the cache of what the last scan found on each photo."""

import os
import sqlite3
import sys
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from exiftool.exceptions import ExifToolExecuteError

from photo_tagger.config import state_dir
from photo_tagger.metadata import (
    FIELD_KEYWORDS,
    FIELD_TITLE,
    iter_field_presence,
    open_scan_cache,
    read_keyword_sets,
    scan,
    scan_cache,
)
from photo_tagger.metadata.scan_cache import PhotoScan, ScanCache, scan_stamp
from photo_tagger.models import KeywordSet
from photo_tagger.vocabulary.build import VocabularyBuildRequest, build_vocabulary


@pytest.fixture(autouse=True)
def _files_settle_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the photos that a test has just made into the cache."""
    monkeypatch.setattr(scan_cache, "_SETTLE_NS", 0)


class _Reader:
    """An ExifTool that answers from a dict, and counts the files it was asked for."""

    version = "13.10"

    def __init__(self, tags: dict[str, dict[str, Any]]) -> None:
        self.tags = tags
        self.asked: list[str] = []

    def get_tags(self, files: list[str], **_kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
        self.asked += [Path(name).name for name in files]
        return [{"SourceFile": name, **self.tags.get(Path(name).name, {})} for name in files]


def _photo(path: Path, text: str = "x") -> Path:
    path.write_text(text)
    return path


def _presence(paths: list[Path], et: Any, cache: ScanCache | None) -> dict[Path, set[str]]:  # noqa: ANN401
    found: dict[Path, set[str]] = {}
    for batch in iter_field_presence(paths, et=et, cache=cache):
        found |= batch.presence
    return found


def test_the_keyword_read_reuses_what_the_field_scan_read(tmp_path: Path) -> None:
    """Adding a folder read every photo, and the vocabulary build read each one again."""
    photo, bare = _photo(tmp_path / "a.jpg"), _photo(tmp_path / "b.jpg")
    et: Any = _Reader(
        {"a.jpg": {"XMP:Subject": ["Plage", "Été"], "XMP:HierarchicalSubject": "Lieu|Plage"}},
    )
    with open_scan_cache() as cache:
        fields = _presence([photo, bare], et, cache)
    assert et.asked == ["a.jpg", "b.jpg"]

    with open_scan_cache() as cache:  # as after a restart
        keywords = read_keyword_sets([photo, bare], et=et, cache=cache)
        again = _presence([photo, bare], et, cache)

    assert et.asked == ["a.jpg", "b.jpg"]
    assert fields == again == {photo: {FIELD_KEYWORDS}, bare: set()}
    assert keywords == {
        photo: KeywordSet(subject=["Plage", "Été"], hierarchical=["Lieu|Plage"]),
        bare: KeywordSet(),
    }


@pytest.mark.parametrize(
    "change",
    [
        "photo",
        pytest.param(
            "same size and time",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="Windows has no change time, so this edit does not show there",
            ),
        ),
        "sidecar added",
        "sidecar changed",
        "sidecar gone",
    ],
)
def test_a_photo_that_changed_is_read_again(tmp_path: Path, change: str) -> None:
    """The photo and its sidecar both count, and so does a sidecar that comes or goes."""
    photo, other = _photo(tmp_path / "a.jpg"), _photo(tmp_path / "b.jpg")
    sidecar = tmp_path / "a.xmp"
    if change in {"sidecar changed", "sidecar gone"}:
        _photo(sidecar)
    et = _Reader({})
    with open_scan_cache() as cache:
        assert _presence([photo, other], et, cache)[photo] == set()
        et.asked.clear()
        match change:
            case "photo":
                _photo(photo, "longer")
            case "same size and time":  # exiftool -P puts the old time back
                before = photo.stat()
                time.sleep(0.05)  # Linux counts change times in ticks of some milliseconds
                _photo(photo, "y")
                os.utime(photo, ns=(before.st_atime_ns, before.st_mtime_ns))
            case "sidecar gone":
                sidecar.unlink()
            case _:
                _photo(sidecar, "longer")
        et.tags = {"a.jpg": {"XMP:Title": "New"}, "a.xmp": {"XMP:Title": "New"}}
        assert _presence([photo, other], et, cache) == {photo: {FIELD_TITLE}, other: set()}

    assert "a.jpg" in et.asked
    assert "b.jpg" not in et.asked


def test_a_photo_that_could_not_be_read_is_not_cached(tmp_path: Path) -> None:
    """Kept as "no keywords", it would stay so after the file is readable again."""
    photo, gone = _photo(tmp_path / "a.jpg"), tmp_path / "gone.jpg"
    et = MagicMock()
    et.get_tags.return_value = [{"SourceFile": str(photo), "ExifTool:Error": "File is empty"}]
    reader = _Reader({"a.jpg": {"XMP:Title": "T"}})
    with open_scan_cache() as cache:
        assert _presence([photo, gone], et, cache) == {}
        assert _presence([photo, gone], reader, cache) == {photo: {FIELD_TITLE}}


def test_a_failed_read_still_tells_what_the_cache_knows(tmp_path: Path) -> None:
    """
    The field scan shows it.

    The keyword count must not: it would be short, and not say so.
    """
    known, new = _photo(tmp_path / "a.jpg"), _photo(tmp_path / "b.jpg")
    broken = MagicMock()
    broken.get_tags.side_effect = ExifToolExecuteError(1, "", "gone", [])
    with open_scan_cache() as cache:
        _presence([known], _Reader({}), cache)
        assert _presence([known, new], broken, cache) == {known: set()}
        assert read_keyword_sets([known, new], et=broken, cache=cache) == {}


def test_a_file_changed_just_now_is_not_cached(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a disk that counts in steps of two seconds, a second change would not show."""
    monkeypatch.setattr(scan_cache, "_SETTLE_NS", 60_000_000_000)
    photo = _photo(tmp_path / "a.jpg")
    assert scan_stamp(photo) is None
    with open_scan_cache() as cache:
        et = _Reader({})
        _presence([photo], et, cache)
        _presence([photo], et, cache)
    assert et.asked == ["a.jpg", "a.jpg"]


@pytest.mark.parametrize("gone", ["after the read", "during the read"])
def test_a_sidecar_that_appears_during_the_read_is_not_kept_for_the_photo_alone(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gone: str,
) -> None:
    """A save beside the scan, then its undo, left the undone keywords in the cache for good."""
    photo, sidecar = _photo(tmp_path / "a.jpg"), tmp_path / "a.xmp"

    list_targets = scan.build_target_index

    def save_first(paths: list[Path]) -> Any:  # noqa: ANN401
        _photo(sidecar)
        return list_targets(paths)

    class Undoing(_Reader):
        def get_tags(self, files: list[str], **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN401
            if gone == "during the read":
                sidecar.unlink()
            return super().get_tags(files, **kwargs)

    with open_scan_cache() as cache:
        with monkeypatch.context() as patched:
            patched.setattr(scan, "build_target_index", save_first)
            found = _presence([photo], Undoing({"a.xmp": {"XMP:Title": "Undone"}}), cache)
        assert found == {photo: {FIELD_TITLE}}
        sidecar.unlink(missing_ok=True)
        assert _presence([photo], _Reader({}), cache) == {photo: set()}


def test_a_time_in_the_future_does_not_hide_a_change_made_just_now(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A camera with its clock ahead dates its photos after today."""
    monkeypatch.setattr(scan_cache, "_SETTLE_NS", 60_000_000_000)
    photo = _photo(tmp_path / "a.jpg")
    later = photo.stat().st_mtime + 3600
    os.utime(photo, (later, later))
    assert scan_stamp(photo) is None


def test_a_name_exiftool_cannot_take_has_no_stamp() -> None:
    """It is never read, so there is nothing to keep of it."""
    assert scan_stamp(Path("a\nb.jpg")) is None


def test_old_entries_go_and_met_ones_stay(tmp_path: Path) -> None:
    """Without this, the photos that were moved or deleted stay in the file for good."""
    db = tmp_path / "scan.sqlite"
    photo = _photo(tmp_path / "a.jpg")
    with closing(ScanCache(db)) as cache:
        cache.put(
            {photo: PhotoScan(), tmp_path / "moved.jpg": PhotoScan()},
            {photo: scan_stamp(photo), tmp_path / "moved.jpg": "old"},
        )
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("UPDATE scan SET seen_on = '2020-01-01' WHERE path LIKE '%moved.jpg'")
        conn.execute("UPDATE scan SET seen_on = '2999-01-01' WHERE path LIKE '%a.jpg'")
    with closing(ScanCache(db)) as cache:
        assert cache.get({photo: scan_stamp(photo)}) == {photo: PhotoScan()}
    with closing(sqlite3.connect(db)) as conn:
        rows = conn.execute("SELECT path, seen_on FROM scan").fetchall()
    assert rows == [(str(photo), datetime.now(tz=UTC).date().isoformat())]


def test_a_cache_that_cannot_be_used_costs_only_the_reads(tmp_path: Path) -> None:
    """A damaged file, or one that breaks during the scan, must not stop it."""
    photo = _photo(tmp_path / "a.jpg")
    et = _Reader({"a.jpg": {"XMP:Title": "T"}})
    db = state_dir() / "scan-cache.sqlite"
    db.parent.mkdir(parents=True, exist_ok=True)
    db.write_text("not a database, and long enough for SQLite to read a header from it" * 20)
    with open_scan_cache() as cache:
        assert cache is None
    db.unlink()
    with open_scan_cache() as cache:
        assert cache is not None
        cache.close()
        assert _presence([photo], et, cache) == {photo: {FIELD_TITLE}}


def test_a_second_build_reads_no_photo_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The build opens the cache by itself, for the command line and the desktop app alike."""
    photos = tuple(_photo(tmp_path / name) for name in ("a.jpg", "b.jpg"))
    et = _Reader({name: {"XMP:Subject": ["Plage"]} for name in ("a.jpg", "b.jpg")})
    helper = MagicMock()
    helper.return_value.__enter__.return_value = et
    monkeypatch.setattr("photo_tagger.metadata.exiftool_io.ExifToolHelper", helper)
    output = tmp_path / "v.txt"
    for _ in range(2):
        build_vocabulary(VocabularyBuildRequest(output=output, photo_paths=photos))
        assert "Plage" in output.read_text(encoding="utf-8").splitlines()
    assert et.asked == ["a.jpg", "b.jpg"]


def test_a_locked_or_read_only_file_still_answers(tmp_path: Path) -> None:
    """The clean-up at the start failed on it, and that cost the whole cache."""
    db = tmp_path / "scan.sqlite"
    photo = _photo(tmp_path / "a.jpg")
    stamps = {photo: scan_stamp(photo)}
    with closing(ScanCache(db)) as cache:
        cache.put({photo: PhotoScan(frozenset({FIELD_TITLE}))}, stamps)
    connect = sqlite3.connect
    with (
        closing(connect(db)) as writer,
        pytest.MonkeyPatch.context() as patched,
    ):
        writer.execute("BEGIN IMMEDIATE")
        patched.setattr(sqlite3, "connect", lambda path: connect(path, timeout=0))
        with closing(ScanCache(db)) as cache:
            assert cache.get(stamps) == {photo: PhotoScan(frozenset({FIELD_TITLE}))}
