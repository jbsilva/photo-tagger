"""
What the last scan found on each photo, kept on disk so the next one need not ask ExifTool again.

The GUI's Tagged column and the vocabulary build both ask what each photo of a library carries.
ExifTool takes minutes to say so for a large one, and the answer rarely changes. An entry holds for
as long as the size and the times of the photo and of its sidecar stay the same.

Only the surveys use it. A read that a write follows always asks the file itself (see
:mod:`photo_tagger.metadata.read`): an entry that is wrong here costs a count, not a caption.
"""

import contextlib
import hashlib
import json
import os
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
lazy from collections.abc import Generator, Mapping
lazy from pathlib import Path

from loguru import logger

from photo_tagger.config import state_dir
from photo_tagger.metadata.exiftool_io import safe_exiftool_path
from photo_tagger.metadata.tags import FIELD_PRESENCE_TAGS, KEYWORD_TAG_TO_FIELD
from photo_tagger.metadata.write_plan import existing_sidecar
from photo_tagger.models import KeywordSet


_FILE_NAME = "scan-cache.sqlite"
# Entries of photos that no scan has met for this long are deleted when the cache opens.
_RETENTION_DAYS = 180
# Bump with any change to how a scan turns ExifTool's answer into fields and keywords. A change of
# the tags it reads needs no bump: they are part of the version below.
_FORMAT = 1
_VERSION = hashlib.blake2b(
    repr((_FORMAT, sorted(FIELD_PRESENCE_TAGS.items()), KEYWORD_TAG_TO_FIELD)).encode(),
    digest_size=8,
).hexdigest()
# A file changed this recently may change again within the same tick of a disk with coarse times
# (exFAT counts in steps of two seconds), and its stamp would not show it. It is read each time.
# A second more than the longest step: a disk's clock can lag a little behind this one.
_SETTLE_NS = 3_000_000_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scan (
    path          TEXT PRIMARY KEY,
    stamp         TEXT NOT NULL,
    fields_json   TEXT NOT NULL,
    keywords_json TEXT NOT NULL,
    seen_on       TEXT NOT NULL
)
"""
_SEEN_ON_INDEX = "CREATE INDEX IF NOT EXISTS scan_seen_on ON scan (seen_on)"


@dataclass(slots=True, frozen=True)
class PhotoScan:
    """What a scan found on one photo and its sidecar."""

    fields: frozenset[str] = frozenset()
    keywords: KeywordSet = field(default_factory=KeywordSet)


def _file_stamp(path: Path) -> str | None:
    """Return the size and times of *path*, or None when it is gone or changed just now."""
    try:
        info = path.stat()
    except OSError:
        return None
    # The change time too: a tool that puts the old modification time back (exiftool -P) cannot put
    # that one back. On Windows it is the creation time, so there such an edit shows only when it
    # changes the size.
    # Each by itself: a modification time in the future (a camera's clock) must not hide the other.
    now = time.time_ns()
    if any(abs(now - changed) < _SETTLE_NS for changed in (info.st_mtime_ns, info.st_ctime_ns)):
        return None
    return f"{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def scan_stamp(image_path: Path) -> str | None:
    """
    Return what an entry of *image_path* must match to hold, or None when it cannot be cached.

    The sidecar is part of it, its absence too: one that appears, goes, or changes makes a new
    stamp. Take the stamp before the read, so a file that changes meanwhile does not match it.
    """
    try:
        safe_exiftool_path(image_path)
    except ValueError:
        return None  # ExifTool is never asked for it, and SQLite may refuse the name as well
    if (photo := _file_stamp(image_path)) is None:
        return None
    if (sidecar := existing_sidecar(image_path)) is None:
        return f"{_VERSION}|{photo}|"
    if (beside := _file_stamp(sidecar)) is None:
        return None
    return f"{_VERSION}|{photo}|{sidecar.name}:{beside}"


def names_sidecar(stamp: str) -> bool:
    """Say whether *stamp* is of a photo with a sidecar."""
    return not stamp.endswith("|")


def _key(path: Path) -> str:
    """Return the name an entry is filed under: the same one from any current folder."""
    return os.path.abspath(path)  # noqa: PTH100 - Path.absolute keeps the ".." parts


class ScanCache:
    """
    The SQLite file behind the scans.

    Each thread opens its own.
    """

    __slots__ = ("_conn",)

    _conn: sqlite3.Connection

    def __init__(self, db_path: Path) -> None:
        """Open or create the cache file at *db_path*."""
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        try:
            self._switch_to_wal()
            with self._conn:
                self._conn.execute(_SCHEMA)
                self._conn.execute(_SEEN_ON_INDEX)
        except BaseException:
            self._conn.close()
            raise
        self._prune()

    def _switch_to_wal(self) -> None:
        """
        Let a build read while a scan writes.

        The cache works without it too.
        """
        # Another process that is making the same file holds the lock this needs.
        with contextlib.suppress(sqlite3.OperationalError):
            mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if mode == "wal":
                # A power cut may cost the last entries, which the next scan reads again. In any
                # other mode it could damage the file.
                self._conn.execute("PRAGMA synchronous=NORMAL")

    def _prune(self) -> None:
        """Delete the entries no scan has met for long; a locked file must not cost the cache."""
        oldest = (datetime.now(tz=UTC) - timedelta(days=_RETENTION_DAYS)).date()
        try:
            with self._conn:
                self._conn.execute("DELETE FROM scan WHERE seen_on < ?", (oldest.isoformat(),))
        except sqlite3.Error as exc:
            logger.warning("scan_cache_prune_failed", error=str(exc))

    def get(self, stamps: Mapping[Path, str | None]) -> dict[Path, PhotoScan]:
        """Return the entry of each photo whose stamp in *stamps* still matches."""
        wanted = {_key(path): path for path, stamp in stamps.items() if stamp is not None}
        if not wanted:
            return {}
        found: dict[Path, PhotoScan] = {}
        try:
            with closing(
                self._conn.execute(
                    "SELECT path, stamp, fields_json, keywords_json, seen_on FROM scan"
                    " WHERE path IN (SELECT value FROM json_each(?))",
                    (json.dumps([*wanted]),),
                ),
            ) as cursor:
                rows = cursor.fetchall()
            today = _today()
            unseen: list[tuple[str, str]] = []
            for key, stamp, fields, keywords, seen_on in rows:
                if stamp != stamps[wanted[key]]:
                    continue
                found[wanted[key]] = PhotoScan(
                    frozenset(json.loads(fields)),
                    KeywordSet(*json.loads(keywords)),
                )
                if seen_on != today:
                    unseen.append((today, key))
            if unseen:
                with self._conn:
                    self._conn.executemany("UPDATE scan SET seen_on = ? WHERE path = ?", unseen)
        except (sqlite3.Error, ValueError, TypeError) as exc:
            logger.warning("scan_cache_get_failed", error=str(exc))
        return found

    def put(self, scans: Mapping[Path, PhotoScan], stamps: Mapping[Path, str | None]) -> None:
        """Keep *scans*, each under the stamp its photo had before the read."""
        today = _today()
        rows = [
            (
                _key(path),
                stamp,
                json.dumps(sorted(scan.fields)),
                json.dumps(
                    [scan.keywords.subject, scan.keywords.hierarchical, scan.keywords.weighted],
                    ensure_ascii=False,
                ),
                today,
            )
            for path, scan in scans.items()
            if (stamp := stamps.get(path)) is not None
        ]
        try:
            with self._conn:
                self._conn.executemany("INSERT OR REPLACE INTO scan VALUES (?, ?, ?, ?, ?)", rows)
        except (sqlite3.Error, ValueError) as exc:
            # ValueError: a keyword that is not valid Unicode.
            logger.warning("scan_cache_put_failed", error=str(exc))

    def close(self) -> None:
        """Close the file; an error there must not hide what the scan found."""
        with contextlib.suppress(sqlite3.Error):
            self._conn.close()


def _today() -> str:
    """Return the day in UTC: fine enough for the retention, and one write a day per photo."""
    return datetime.now(tz=UTC).date().isoformat()


@contextlib.contextmanager
def open_scan_cache() -> Generator[ScanCache | None]:
    """Yield the user's scan cache, or None when it cannot be opened: the scan then reads all."""
    path = state_dir() / _FILE_NAME
    try:
        cache = ScanCache(path)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("scan_cache_open_failed", file=str(path), error=str(exc))
        yield None
        return
    try:
        yield cache
    finally:
        cache.close()
