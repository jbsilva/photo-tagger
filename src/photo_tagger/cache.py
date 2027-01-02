"""
SQLite-backed cache for vision-language inference results.

Keyed by (image content hash, namespace), where the namespace combines model name with a digest of
every other input that shapes an answer: base user prompt, output language, sampling settings, JPEG
quality/dimensions. Reruns with identical inputs skip the model call; reruns with any of those
changed automatically land in a fresh namespace instead of replaying stale results. The one
inference setting left out is ``max_tokens``, which cannot shape a stored answer; see
:func:`build_cache_namespace`.

Persistence is a single SQLite file. SQLite handles atomicity and crash safety for us, so the only
synchronization concern is the in-process lock that guards the shared sqlite3 Connection across
worker threads.
"""

import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Self
lazy from types import TracebackType

from loguru import logger

from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE
from photo_tagger.models import InferenceResult


_HASH_DIGEST_BYTES = 16  # 128-bit BLAKE2b; collisions are not a realistic concern here.
_CONFIG_DIGEST_BYTES = 8  # short fingerprint, plenty for distinguishing configs.

# Entries written longer ago than this are deleted when the cache opens; a hit does not renew one.
# Every settings change writes to a fresh namespace and orphans the old rows, so without pruning
# the file only ever grows.
CACHE_RETENTION_DAYS = 180


def hash_image_file(path: Path) -> str:
    """Return a hex BLAKE2b digest of *path*'s bytes for cache lookup."""
    with path.open("rb") as fh:
        digest = hashlib.file_digest(fh, lambda: hashlib.blake2b(digest_size=_HASH_DIGEST_BYTES))
    return digest.hexdigest()


def build_cache_namespace(  # noqa: PLR0913 - each kwarg is a distinct input to the digest.
    model_name: str,
    *,
    base_prompt: str,
    temperature: float,
    frequency_penalty: float,
    jpeg_dimensions: int,
    jpeg_quality: int,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    hint: str = "",
    vocabulary: str = "",
    thinking: bool = True,
) -> str:
    """
    Combine *model_name* with a digest of the inputs the user controls that shape an answer.

    The returned string is suitable as ``model_name`` for :class:`InferenceCache`. Two runs that
    match on every argument share cache entries; if any of them differs the digest changes and the
    cache treats them as separate namespaces.

    Only what the user chose goes in: their prompt text (*base_prompt*), their run *hint*, their
    *vocabulary* (see :meth:`Vocabulary.cache_fingerprint`), and the settings. Text the code wraps
    around them (the hint framing, the vocabulary header and its line format, the system prompt)
    stays out, so rewording it in a release never empties anybody's cache. *output_language* is
    the system prompt's one runtime input, so it is in.

    The numbers are normalized before hashing: a config file gives the GUI ``1`` where the CLI's
    parser gives ``1.0``, and the two frontends must still share entries. The hint, the
    vocabulary, and *thinking* turned off are added only when set, which keeps the digest of a plain
    run what it always was.

    ``max_tokens`` is deliberately absent, and it is the one omission worth explaining. The cap can
    only ever abort a call: an answer that reaches it is incomplete, fails validation, and never
    reaches the cache. No stored row was therefore shaped by the cap in force when it was written,
    and raising or lowering it to escape a model stuck in a repetition loop (the one reason it is
    ever reached) must not cost the user their whole cache.
    """
    h = hashlib.blake2b(digest_size=_CONFIG_DIGEST_BYTES)
    payload = (
        f"{base_prompt}\0t={float(temperature)}"
        f"\0fp={float(frequency_penalty)}\0d={int(jpeg_dimensions)}\0q={int(jpeg_quality)}"
        f"\0l={output_language}"
    )
    if hint := hint.strip():
        payload += f"\0h={hint}"
    if vocabulary:
        payload += f"\0v={vocabulary}"
    if not thinking:
        payload += "\0think=off"
    h.update(payload.encode("utf-8"))
    return f"{model_name}#{h.hexdigest()}"


def build_video_cache_namespace(  # noqa: PLR0913 - each kwarg is a distinct input to the digest.
    model_name: str,
    *,
    base_prompt: str,
    temperature: float,
    frequency_penalty: float,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    hint: str = "",
    vocabulary: str = "",
    thinking: bool = True,
) -> str:
    """
    Return the namespace videos file their answers under, apart from the photos'.

    The same inputs as :func:`build_cache_namespace` but the JPEG size and quality: those shape a
    photo, while a video's key is the hash of its contact sheet, whose bytes already hold every
    sheet setting. So changing --jpeg-dimensions keeps every video answer.
    """
    h = hashlib.blake2b(digest_size=_CONFIG_DIGEST_BYTES)
    payload = (
        f"video\0{base_prompt}\0t={float(temperature)}\0fp={float(frequency_penalty)}"
        f"\0l={output_language}"
    )
    if hint := hint.strip():
        payload += f"\0h={hint}"
    if vocabulary:
        payload += f"\0v={vocabulary}"
    if not thinking:
        payload += "\0think=off"
    h.update(payload.encode("utf-8"))
    return f"{model_name}#{h.hexdigest()}"


def video_cache_key(sheet_hash: str) -> str:
    """Return the cache key of a video's answer: its sheet's hash, marked apart from photo keys."""
    return f"video-sheet:{sheet_hash}"


@dataclass(frozen=True, slots=True)
class KnownSheet:
    """
    What the cache remembers of a video's sheet, found by the video file's fingerprint.

    With it, a rerun finds the answer and builds the prompt with no decode: the key of the answer,
    the times of the sheet's frames, and the clip's length.
    """

    sheet_key: str
    times: tuple[float, ...]
    duration: float


def content_cache_key(image_path: Path, content_hash: str | None) -> str | None:
    """
    Return the cache key for *image_path*'s pixel content, or None if it cannot be hashed.

    Prefers exiftool's ImageDataHash (*content_hash*, read alongside the image context), which
    covers the image stream only. That makes the key independent of metadata, so embedding tags does
    not change it and a later run over the same photo still hits the cache. Formats exiftool cannot
    hash that way fall back to hashing the whole file; for those, re-embedding metadata does change
    the key. A hashing failure is logged and the photo then runs without caching.
    """
    if content_hash is not None:
        return content_hash
    try:
        return hash_image_file(image_path)
    except OSError as exc:
        logger.warning("inference_cache_hash_failed", file=image_path.name, error=str(exc))
        return None


def open_cache(db_path: Path | None, *, namespace: str) -> InferenceCache | None:
    """
    Open the SQLite cache at *db_path*, or warn and degrade to no-cache on failure.

    Returns ``None`` when *db_path* is ``None`` or the cache cannot be opened. Open failures
    (permission denied, corrupt DB, unwritable parent dir) log a warning and let the run proceed
    without caching, since losing the cache should never block tagging photos.
    """
    if db_path is None:
        return None
    try:
        return InferenceCache(db_path, model_name=namespace)
    except (OSError, sqlite3.Error) as exc:
        logger.warning("inference_cache_open_failed", file=str(db_path), error=str(exc))
        return None


# The namespace of a run's in-memory cache: it holds one model's answers for one run, so any name
# serves.
_MEMORY_NAMESPACE = "run"


def open_memory_cache(namespace: str = _MEMORY_NAMESPACE) -> InferenceCache | None:
    """
    Open a cache that lives in memory for one run, or None when SQLite cannot open one.

    A run without ``--cache-file`` uses it when two photos may be copies of each other, so the
    copies cost one model call. Nothing is written to disk, and the answers go with the run. A cache
    that outlives one set of settings (the GUI's watch) passes their *namespace*.
    """
    return open_cache(Path(":memory:"), namespace=namespace)


def safe_cache_get(
    cache: InferenceCache,
    cache_key: str,
    *,
    file_name: str,
) -> InferenceResult | None:
    """Return the cached result for *cache_key*, treating any read error as a miss."""
    try:
        return cache.get(cache_key)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the photo.
        logger.warning("inference_cache_get_failed", file=file_name, error=str(exc))
        return None


def safe_cache_put(
    cache: InferenceCache,
    cache_key: str,
    inference: InferenceResult,
    *,
    file_name: str,
    repair_tried: bool = False,
) -> None:
    """Store *inference* under *cache_key*, logging and swallowing any storage error."""
    try:
        cache.put(cache_key, inference, repair_tried=repair_tried)
    except Exception as exc:  # noqa: BLE001 - sqlite errors must not abort the photo.
        logger.warning("inference_cache_put_failed", file=file_name, error=str(exc))


_SCHEMA = """
CREATE TABLE IF NOT EXISTS inference (
    image_hash    TEXT NOT NULL,
    model         TEXT NOT NULL,
    title         TEXT NOT NULL,
    description   TEXT NOT NULL,
    keywords_json TEXT NOT NULL,
    input_tokens  INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens  INTEGER NOT NULL DEFAULT 0,
    seconds       REAL    NOT NULL DEFAULT 0.0,
    created_at    TEXT    NOT NULL,
    repair_tried  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (image_hash, model)
)
"""
# 1 once --repair-language asked again about the cached answer and got a mixed answer back. The
# photo shows that text (a sign), so asking on every rerun would pay for the same answer forever.
# Not part of the key: a write of a new answer resets it.
_REPAIR_TRIED_COLUMN = "repair_tried"
# The prune at every open deletes by age; without this it read the whole table to find old rows.
_CREATED_AT_INDEX = "CREATE INDEX IF NOT EXISTS inference_created_at ON inference (created_at)"
# A video file's fingerprint (see photo_tagger.video.fingerprint) to its sheet's key. It holds no
# answer, so it has no namespace: one decode serves every model and prompt. Same retention.
_VIDEO_SHEET_SCHEMA = """
CREATE TABLE IF NOT EXISTS video_sheet (
    fingerprint TEXT PRIMARY KEY,
    sheet_key   TEXT NOT NULL,
    times_json  TEXT NOT NULL,
    duration    REAL NOT NULL,
    created_at  TEXT NOT NULL
)
"""


class InferenceCache:
    """Sqlite-backed lookup table for InferenceResult by (image hash, model)."""

    __slots__ = ("_conn", "_lock", "_model", "_owns_connection", "_path")

    _conn: sqlite3.Connection
    _lock: threading.Lock
    _model: str
    _owns_connection: bool
    _path: Path

    def __init__(self, db_path: Path, *, model_name: str) -> None:
        """Open or create the cache file at *db_path* for the given model."""
        # check_same_thread=False is safe because every read and write is wrapped
        # in the per-cache lock below; we deliberately serialize all DB access.
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        # Every other attribute is set before the first statement runs, so nothing on this class
        # can reach a half-built instance. The prune below used to run before the lock existed,
        # which worked only because it happened not to take it.
        self._lock = threading.Lock()
        self._model = model_name
        self._path = db_path
        self._owns_connection = True
        try:
            self._switch_to_wal()
            self._conn.execute(_SCHEMA)
            self._add_repair_tried_column()
            self._conn.execute(_CREATED_AT_INDEX)
            self._conn.execute(_VIDEO_SHEET_SCHEMA)
            self._conn.commit()
            self._prune_stale_rows()
        except BaseException:
            # open_cache degrades to "no cache" on failure; without this close the connection
            # (and its file handle) would leak for the life of the process.
            self._conn.close()
            raise
        logger.debug("inference_cache_opened", file=str(db_path), model=model_name)

    def _switch_to_wal(self) -> None:
        """
        Keep other processes (a concurrent CLI run, the GUI) from blocking behind this one's writes.

        Within this process the cache's own lock serializes everything anyway. The switch does not
        wait for a lock as other statements do, so it fails while another run creates the same file.
        That run makes the switch, or the next one to open the file. The cache works without it.
        """
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError as exc:
            logger.debug("inference_cache_wal_skipped", file=str(self._path), error=str(exc))

    def _has_repair_tried_column(self) -> bool:
        """Say whether the inference table already has the repair flag."""
        with closing(self._conn.execute("PRAGMA table_info(inference)")) as cur:
            return _REPAIR_TRIED_COLUMN in {row[1] for row in cur.fetchall()}

    def _add_repair_tried_column(self) -> None:
        """Add the repair flag to a cache file that an earlier release made without it."""
        if self._has_repair_tried_column():
            return
        try:
            self._conn.execute(
                "ALTER TABLE inference ADD COLUMN repair_tried INTEGER NOT NULL DEFAULT 0",
            )
        except sqlite3.OperationalError:
            # Another run that opened the same old file added it first ("duplicate column name").
            if not self._has_repair_tried_column():
                raise

    def _prune_stale_rows(self) -> None:
        """
        Delete entries older than :data:`CACHE_RETENTION_DAYS`, best-effort.

        ``created_at`` holds same-format UTC ISO-8601 strings, so a lexicographic comparison is a
        chronological one. A prune failure (a lock held by a concurrent run) must not disable
        caching, so it only logs.
        """
        cutoff = (datetime.now(tz=UTC) - timedelta(days=CACHE_RETENTION_DAYS)).isoformat()
        try:
            with self._conn:  # implicit transaction; commits on success
                pruned = self._conn.execute(
                    "DELETE FROM inference WHERE created_at < ?",
                    (cutoff,),
                ).rowcount
                self._conn.execute("DELETE FROM video_sheet WHERE created_at < ?", (cutoff,))
        except sqlite3.Error as exc:
            logger.warning("inference_cache_prune_failed", error=str(exc))
            return
        if pruned > 0:
            logger.info("inference_cache_pruned", rows=pruned, retention_days=CACHE_RETENTION_DAYS)

    def get(self, image_hash: str) -> InferenceResult | None:
        """Return the cached InferenceResult for *image_hash*, or None on miss."""
        with (
            self._lock,
            closing(
                self._conn.execute(
                    "SELECT title, description, keywords_json,"
                    " input_tokens, output_tokens, total_tokens, seconds"
                    " FROM inference WHERE image_hash = ? AND model = ?",
                    (image_hash, self._model),
                ),
            ) as cur,
        ):
            row = cur.fetchone()
        if row is None:
            return None
        return InferenceResult(
            title=row[0],
            description=row[1],
            keywords=json.loads(row[2]),
            input_tokens=row[3],
            output_tokens=row[4],
            total_tokens=row[5],
            seconds=row[6],
        )

    def put(self, image_hash: str, result: InferenceResult, *, repair_tried: bool = False) -> None:
        """
        Insert or update the cache entry for *image_hash* under the active model.

        The repair flag goes in with the answer: set in a second step, another worker could read
        the answer without it in between and pay for the same repair again.
        """
        # The connection's own block rolls a failed write back, as in remember_sheet.
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO inference"
                " (image_hash, model, title, description, keywords_json,"
                "  input_tokens, output_tokens, total_tokens, seconds, created_at, repair_tried)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    image_hash,
                    self._model,
                    result.title,
                    result.description,
                    json.dumps(result.keywords),
                    result.input_tokens,
                    result.output_tokens,
                    result.total_tokens,
                    result.seconds,
                    datetime.now(tz=UTC).isoformat(),
                    int(repair_tried),
                ),
            )

    def repair_tried(self, image_hash: str) -> bool:
        """Say whether a repair of the answer cached for *image_hash* came back mixed again."""
        with (
            self._lock,
            closing(
                self._conn.execute(
                    "SELECT repair_tried FROM inference WHERE image_hash = ? AND model = ?",
                    (image_hash, self._model),
                ),
            ) as cur,
        ):
            row = cur.fetchone()
        return bool(row and row[0])

    def mark_repair_tried(self, image_hash: str) -> None:
        """Note that a repair of the answer cached for *image_hash* came back mixed again."""
        with self._lock, self._conn:
            self._conn.execute(
                "UPDATE inference SET repair_tried = 1 WHERE image_hash = ? AND model = ?",
                (image_hash, self._model),
            )

    def known_sheet(self, fingerprint: str) -> KnownSheet | None:
        """Return what the cache remembers of the sheet of the video with *fingerprint*."""
        with (
            self._lock,
            closing(
                self._conn.execute(
                    "SELECT sheet_key, times_json, duration FROM video_sheet WHERE fingerprint = ?",
                    (fingerprint,),
                ),
            ) as cur,
        ):
            row = cur.fetchone()
        if row is None:
            return None
        return KnownSheet(sheet_key=row[0], times=tuple(json.loads(row[1])), duration=row[2])

    def remember_sheet(self, fingerprint: str, sheet: KnownSheet) -> None:
        """Remember *sheet* as the one of the video with *fingerprint*."""
        # The connection's own block rolls a failed write back: the error is swallowed upstream,
        # and an open transaction would hold every other worker's write.
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO video_sheet"
                " (fingerprint, sheet_key, times_json, duration, created_at)"
                " VALUES (?, ?, ?, ?, ?)",
                (
                    fingerprint,
                    sheet.sheet_key,
                    json.dumps(sheet.times),
                    sheet.duration,
                    datetime.now(tz=UTC).isoformat(),
                ),
            )

    def in_namespace(self, namespace: str) -> InferenceCache:
        """
        Return a view of this cache file that files answers under *namespace*.

        Videos keep their answers apart from photos (their settings differ), in the same file and on
        the same connection and lock. Closing the view leaves this cache open.
        """
        view = object.__new__(InferenceCache)
        view._conn = self._conn
        view._lock = self._lock
        view._model = namespace
        view._path = self._path
        view._owns_connection = False
        return view

    def __enter__(self) -> Self:
        """Return the cache for use in a ``with`` block."""
        return self

    def __exit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _tb: TracebackType | None,
    ) -> None:
        """Close the cache when leaving the ``with`` block."""
        self.close()

    def close(self) -> None:
        """
        Close the underlying connection; safe to call multiple times.

        Storage errors during close are logged and swallowed so that the close path can never mask
        the run's actual exit reason.
        """
        if not self._owns_connection:
            return
        with self._lock:
            try:
                self._conn.close()
            except sqlite3.Error as exc:
                logger.warning("inference_cache_close_failed", error=str(exc))
