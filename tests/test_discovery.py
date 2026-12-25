"""Tests for input discovery and skip-list handling."""

import os
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal, cast
from unittest.mock import patch

import pytest
from filelock import Timeout
from loguru import logger
lazy from loguru import Message

from photo_tagger.discovery import (
    apply_date_filter,
    apply_skip_file,
    apply_skip_tagged,
    filter_skipped_files,
    load_skip_list,
    make_skip_list_appender,
    parse_extensions,
    resolve_image_batch,
    resolve_image_files,
    skip_list_matches,
)
from photo_tagger.errors import DiscoveryError


class _ResolveRaisingPath:
    """Path-like whose .resolve() raises OSError, to exercise the resolve guard."""

    def __init__(self, name: str) -> None:
        self._name = name

    def resolve(self) -> Path:
        msg = "cannot resolve"
        raise OSError(msg)

    def is_dir(self) -> bool:
        return False

    def is_file(self) -> bool:
        return True

    def exists(self) -> bool:
        return False

    @property
    def name(self) -> str:
        return self._name

    def __str__(self) -> str:
        return self._name


def test_parse_extensions_drops_blanks_and_dots() -> None:
    """Blank entries and stray dots collapse to nothing."""
    assert parse_extensions("") == set()
    assert parse_extensions(", , .") == set()
    assert parse_extensions("cr3,.jpg, , png") == {".cr3", ".jpg", ".png"}


def test_parse_extensions_normalizes_input() -> None:
    """Whitespace is trimmed, leading dots added, and the given casing preserved."""
    assert parse_extensions("cr3, jpg ,PNG") == {".cr3", ".jpg", ".PNG"}


def test_resolve_image_batch_exits_on_unknown_extension() -> None:
    """Empty / dotted-only extension strings exit before touching the filesystem."""
    with pytest.raises(DiscoveryError):
        resolve_image_batch([], "", recursive=False)


def test_resolve_image_batch_exits_when_inputs_missing() -> None:
    """No --input paths is a hard error so we never silently skip the run."""
    with pytest.raises(DiscoveryError):
        resolve_image_batch(None, "cr3", recursive=False)


def test_resolve_image_batch_exits_when_directory_yields_nothing(tmp_path: Path) -> None:
    """A non-empty directory with no matching extensions also exits."""
    (tmp_path / "note.txt").write_text("hello")
    with pytest.raises(DiscoveryError):
        resolve_image_batch([tmp_path], "cr3", recursive=False)


def test_resolve_image_batch_matches_extensions_case_insensitively(tmp_path: Path) -> None:
    """Canon-style .CR3 files are accepted with --ext cr3 (the matching is case-insensitive)."""
    canon_upper = tmp_path / "IMG_0001.CR3"
    canon_upper.write_text("x")
    other = tmp_path / "note.txt"
    other.write_text("x")

    result = resolve_image_batch([tmp_path], "cr3", recursive=False)
    assert {p.resolve() for p in result} == {canon_upper.resolve()}


def test_resolve_image_batch_mixed_case_extensions_and_files(tmp_path: Path) -> None:
    """Mixed-case directory entries all match a single lowercase extension spec."""
    lower = tmp_path / "a.cr3"
    upper = tmp_path / "b.CR3"
    titlecase = tmp_path / "c.Cr3"
    for path in (lower, upper, titlecase):
        path.write_text("x")

    result = resolve_image_batch([tmp_path], "CR3", recursive=False)
    assert {p.resolve() for p in result} == {
        lower.resolve(),
        upper.resolve(),
        titlecase.resolve(),
    }


def test_resolve_image_batch_returns_files(tmp_path: Path) -> None:
    """Happy path returns the resolved file list, deduplicated."""
    a = tmp_path / "a.cr3"
    a.write_text("x")
    b = tmp_path / "b.jpg"
    b.write_text("x")

    result = resolve_image_batch([tmp_path, a], "cr3,jpg", recursive=False)
    assert {p.resolve() for p in result} == {a.resolve(), b.resolve()}


def test_load_skip_list_strips_blank_and_comment_lines(tmp_path: Path) -> None:
    """Blank lines and lines starting with '#' are dropped from the skip list."""
    skip_file = tmp_path / "skip.txt"
    skip_file.write_text("\n# comment\nkeep.cr3\n  also.jpg\n")
    assert load_skip_list(skip_file) == {"keep.cr3", "also.jpg"}


def test_load_skip_list_warns_when_empty(tmp_path: Path) -> None:
    """An empty skip file returns an empty set instead of crashing."""
    skip_file = tmp_path / "empty.txt"
    skip_file.write_text("# only comments\n\n")
    assert load_skip_list(skip_file) == set()


def test_a_missing_skip_list_that_must_exist_is_an_error(tmp_path: Path) -> None:
    """The read itself says so: a check before it could still see the list go away in between."""
    with pytest.raises(DiscoveryError, match="is gone"):
        load_skip_list(tmp_path / "skip.txt", must_exist=True)


def test_load_skip_list_exits_on_io_error(tmp_path: Path) -> None:
    """A skip file that exists but cannot be read is a hard error: filtering is never skipped."""
    unreadable = tmp_path / "a-folder.txt"
    unreadable.mkdir()
    with pytest.raises(DiscoveryError):
        load_skip_list(unreadable)


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_skip_list_that_cannot_be_reached_is_not_a_missing_one(tmp_path: Path) -> None:
    """``Path.exists`` is False for any error, so the photos on the list were tagged again."""
    skip_file = tmp_path / "skip.txt"
    skip_file.symlink_to(skip_file)  # a loop: there, but every access fails, as on a sick share
    with pytest.raises(DiscoveryError):
        load_skip_list(skip_file)


def test_filter_skipped_files_supports_name_and_path(tmp_path: Path) -> None:
    """Both bare filenames and full paths in the skip list match."""
    a = tmp_path / "a.cr3"
    b = tmp_path / "b.cr3"
    c = tmp_path / "c.cr3"
    for path in (a, b, c):
        path.write_text("x")

    expected_skipped = 2
    kept, skipped = filter_skipped_files([a, b, c], {"a.cr3", str(b)})
    assert kept == [c]
    assert skipped == expected_skipped


def test_filter_skipped_files_passthrough_when_empty(tmp_path: Path) -> None:
    """An empty skip set returns the input list unchanged."""
    a = tmp_path / "a.cr3"
    a.write_text("x")
    kept, skipped = filter_skipped_files([a], set())
    assert kept == [a]
    assert skipped == 0


def test_skip_list_matches_returns_matched_paths(tmp_path: Path) -> None:
    """The matched set covers both bare-filename and full-path entries, ignoring case."""
    a = tmp_path / "a.cr3"
    b = tmp_path / "b.cr3"
    c = tmp_path / "c.cr3"
    matched = skip_list_matches([a, b, c], {"A.CR3", str(b)})
    assert matched == {a, b}


def test_skip_list_matches_empty_set_matches_nothing(tmp_path: Path) -> None:
    """An empty skip set yields an empty match set rather than every file."""
    assert skip_list_matches([tmp_path / "a.cr3"], set()) == set()


def test_apply_skip_file_returns_input_when_no_skip_file(tmp_path: Path) -> None:
    """A None skip-file means no filtering happens at all."""
    a = tmp_path / "a.cr3"
    a.write_text("x")
    assert apply_skip_file([a], None) == [a]


def test_apply_skip_file_filters(tmp_path: Path) -> None:
    """Files listed in the skip file are removed from the batch."""
    a = tmp_path / "a.cr3"
    b = tmp_path / "b.cr3"
    a.write_text("x")
    b.write_text("x")
    skip_file = tmp_path / "skip.txt"
    skip_file.write_text("a.cr3\n")
    assert apply_skip_file([a, b], skip_file) == [b]


def test_apply_skip_tagged_disabled_returns_input(tmp_path: Path) -> None:
    """skip_tagged=False is a no-op even when find_tagged_images would match."""
    a = tmp_path / "a.cr3"
    a.write_text("x")
    # Patch as a sanity check: nothing should call find_tagged_images when disabled.
    with patch("photo_tagger.discovery.find_tagged_images") as finder:
        result = apply_skip_tagged([a], skip_tagged=False)
    assert result == [a]
    finder.assert_not_called()


def test_apply_skip_tagged_empty_input_skips_metadata_call(tmp_path: Path) -> None:
    """An empty batch returns immediately without invoking exiftool."""
    with patch("photo_tagger.discovery.find_tagged_images") as finder:
        result = apply_skip_tagged([], skip_tagged=True)
    assert result == []
    finder.assert_not_called()


def test_apply_skip_tagged_drops_tagged_paths(tmp_path: Path) -> None:
    """Paths returned by find_tagged_images are filtered out of the batch."""
    a = tmp_path / "a.cr3"
    b = tmp_path / "b.cr3"
    c = tmp_path / "c.cr3"
    for path in (a, b, c):
        path.write_text("x")
    with patch("photo_tagger.discovery.find_tagged_images", return_value={a, c}):
        kept = apply_skip_tagged([a, b, c], skip_tagged=True)
    assert kept == [b]


def test_apply_skip_tagged_returns_all_when_none_tagged(tmp_path: Path) -> None:
    """If no images are detected as tagged, the original batch passes through."""
    a = tmp_path / "a.cr3"
    a.write_text("x")
    with patch("photo_tagger.discovery.find_tagged_images", return_value=set()):
        kept = apply_skip_tagged([a], skip_tagged=True)
    assert kept == [a]


def test_make_skip_list_appender_returns_none_for_no_path() -> None:
    """No path means no callback (callers treat None as 'do nothing')."""
    assert make_skip_list_appender(None) is None


def test_make_skip_list_appender_creates_and_appends(tmp_path: Path) -> None:
    """
    A non-existent skip file is created and gets one full path per success.

    Full paths, not bare names: duplicate camera filenames across folders would otherwise make a
    resumed recursive run silently skip photos that were never processed.
    """
    skip_file = tmp_path / "processed.txt"
    appender = make_skip_list_appender(skip_file)
    assert appender is not None
    appender(tmp_path / "IMG_0001.CR3")
    appender(tmp_path / "IMG_0002.CR3")
    assert skip_file.read_text(encoding="utf-8").splitlines() == [
        str(tmp_path / "IMG_0001.CR3"),
        str(tmp_path / "IMG_0002.CR3"),
    ]


def test_make_skip_list_appender_skips_existing_entries(tmp_path: Path) -> None:
    """Entries already in the file (paths, or bare names from older versions) are not re-added."""
    skip_file = tmp_path / "processed.txt"
    skip_file.write_text("IMG_0001.CR3\n# user note\n\n")
    appender = make_skip_list_appender(skip_file)
    assert appender is not None
    appender(tmp_path / "IMG_0001.CR3")  # named by an old-format entry, should not duplicate
    appender(tmp_path / "IMG_0002.CR3")
    lines = skip_file.read_text(encoding="utf-8").splitlines()
    assert sum("IMG_0001.CR3" in line for line in lines) == 1
    assert str(tmp_path / "IMG_0002.CR3") in lines


def test_make_skip_list_appender_does_not_repeat_within_a_run(tmp_path: Path) -> None:
    """Repeated calls with the same photo in one run only append it once."""
    skip_file = tmp_path / "processed.txt"
    appender = make_skip_list_appender(skip_file)
    assert appender is not None
    target = tmp_path / "IMG_0001.CR3"
    appender(target)
    appender(target)
    assert skip_file.read_text(encoding="utf-8").splitlines() == [str(target)]


def test_make_skip_list_appender_creates_missing_parent_directory(tmp_path: Path) -> None:
    """
    The cross-process lock file lives next to skip_file, so its parent dir must be created.

    It must exist before the first append, not left for open("a") to discover it is missing.
    """
    skip_file = tmp_path / "nested" / "deeper" / "processed.txt"
    appender = make_skip_list_appender(skip_file)
    assert appender is not None
    appender(tmp_path / "IMG_0001.CR3")
    assert skip_file.read_text(encoding="utf-8").splitlines() == [str(tmp_path / "IMG_0001.CR3")]


def test_make_skip_list_appender_survives_parent_mkdir_failure(tmp_path: Path) -> None:
    """A failure creating skip_file's parent dir is logged, not raised, at construction time."""
    skip_file = tmp_path / "nested" / "processed.txt"
    path_cls = skip_file.__class__
    original_mkdir = path_cls.mkdir

    def _exploding_mkdir(self: Path, *args: object, **kwargs: object) -> None:
        msg = "permission denied"
        raise OSError(msg)

    path_cls.mkdir = _exploding_mkdir  # type: ignore[method-assign, ty:invalid-assignment]
    try:
        appender = make_skip_list_appender(skip_file)
    finally:
        path_cls.mkdir = original_mkdir  # type: ignore[method-assign]
    assert appender is not None


def test_make_skip_list_appender_survives_lock_timeout(tmp_path: Path) -> None:
    """
    Losing the race for the cross-process lock skips this one entry, never hangs or raises.

    Regression test: the lock used to have no timeout at all (block forever), which on a filesystem
    without native flock support can wait on a marker file a crashed peer on another host left
    behind and can never prove is stale.
    """
    skip_file = tmp_path / "processed.txt"
    appender = make_skip_list_appender(skip_file)
    assert appender is not None

    def _timeout(self: object) -> None:
        raise Timeout(str(skip_file) + ".lock")

    with patch("photo_tagger.discovery.FileLock.acquire", _timeout):
        appender(tmp_path / "IMG_0001.CR3")  # must not raise or hang

    assert not skip_file.exists()  # never got past the lock to write anything


def test_make_skip_list_appender_reloads_entries_written_by_another_process(
    tmp_path: Path,
) -> None:
    """
    Two appenders sharing one file never duplicate or lose entries, even after both wrote.

    Simulates two processes sharing one --append-to-skip-file. Membership is re-read from disk under
    the lock on every call rather than cached, so neither appender's own prior activity can fool it
    into skipping a reload and missing the other's write (a cached-mtime approach would be
    vulnerable here: both appenders would already have a concrete, non-None mtime of their own
    before the shared entry is written).
    """
    skip_file = tmp_path / "processed.txt"
    appender_a = make_skip_list_appender(skip_file)
    appender_b = make_skip_list_appender(skip_file)
    assert appender_a is not None
    assert appender_b is not None

    a_entry = tmp_path / "IMG_0001.CR3"
    b_entry = tmp_path / "IMG_0002.CR3"
    appender_a(a_entry)  # each appender now has its own prior-write history
    appender_b(b_entry)

    shared_entry = tmp_path / "IMG_0003.CR3"
    appender_b(shared_entry)
    appender_a(shared_entry)  # must see appender_b's write and not duplicate it

    lines = skip_file.read_text(encoding="utf-8").splitlines()
    assert sorted(lines) == sorted(str(p) for p in (a_entry, b_entry, shared_entry))


def _set_mtime(path: Path, when: datetime) -> None:
    """Stamp *path*'s mtime to *when* (UTC) so date-filter tests are deterministic."""
    ts = when.timestamp()
    os.utime(path, (ts, ts))


def test_apply_date_filter_returns_input_when_no_bounds(tmp_path: Path) -> None:
    """Neither bound set means no filtering happens at all."""
    a = tmp_path / "a.cr3"
    a.write_text("x")
    assert apply_date_filter([a]) == [a]


def test_apply_date_filter_drops_files_older_than_newer_than_bound(tmp_path: Path) -> None:
    """--newer-than rejects files whose mtime is on or before the bound."""
    old = tmp_path / "old.cr3"
    new = tmp_path / "new.cr3"
    old.write_text("x")
    new.write_text("x")
    boundary = datetime(2024, 1, 1, tzinfo=UTC)
    _set_mtime(old, boundary - timedelta(days=1))
    _set_mtime(new, boundary + timedelta(days=1))

    kept = apply_date_filter([old, new], newer_than=boundary)
    assert kept == [new]


def test_apply_date_filter_drops_files_newer_than_older_than_bound(tmp_path: Path) -> None:
    """--older-than rejects files whose mtime is on or after the bound."""
    old = tmp_path / "old.cr3"
    new = tmp_path / "new.cr3"
    old.write_text("x")
    new.write_text("x")
    boundary = datetime(2024, 6, 1, tzinfo=UTC)
    _set_mtime(old, boundary - timedelta(days=30))
    _set_mtime(new, boundary + timedelta(days=30))

    kept = apply_date_filter([old, new], older_than=boundary)
    assert kept == [old]


def test_apply_date_filter_supports_window(tmp_path: Path) -> None:
    """Combining --newer-than and --older-than selects an open interval."""
    before = tmp_path / "before.cr3"
    inside = tmp_path / "inside.cr3"
    after = tmp_path / "after.cr3"
    for path in (before, inside, after):
        path.write_text("x")
    start = datetime(2024, 1, 1, tzinfo=UTC)
    end = datetime(2024, 12, 31, tzinfo=UTC)
    _set_mtime(before, start - timedelta(days=1))
    _set_mtime(inside, datetime(2024, 6, 15, tzinfo=UTC))
    _set_mtime(after, end + timedelta(days=1))

    kept = apply_date_filter([before, inside, after], newer_than=start, older_than=end)
    assert kept == [inside]


def test_apply_date_filter_excludes_the_exact_boundary(tmp_path: Path) -> None:
    """
    A file whose mtime equals the bound is dropped by BOTH bounds.

    That is the documented "on or before" / "on or after" semantics; it guards the <= / >=
    comparisons against an off-by-one regression to strict inequality, which the existing
    plus/minus-a-day fixtures cannot see.
    """
    at_bound = tmp_path / "at.cr3"
    at_bound.write_text("x")
    boundary = datetime(2024, 6, 1, tzinfo=UTC)
    _set_mtime(at_bound, boundary)

    assert apply_date_filter([at_bound], newer_than=boundary) == []
    assert apply_date_filter([at_bound], older_than=boundary) == []


def test_apply_date_filter_logs_warning_for_unreadable_stat(tmp_path: Path) -> None:
    """A path that fails stat() is logged and skipped, not raised."""
    ghost = tmp_path / "ghost.cr3"  # never created
    kept = apply_date_filter([ghost], newer_than=datetime(2020, 1, 1, tzinfo=UTC))
    assert kept == []


def test_make_skip_list_appender_is_thread_safe(tmp_path: Path) -> None:
    """Under concurrent writes the file contains exactly one entry per unique name."""
    skip_file = tmp_path / "processed.txt"
    appender = make_skip_list_appender(skip_file)
    assert appender is not None

    image_count = 50
    duplicates_per_image = 4
    paths = [tmp_path / f"IMG_{i:04d}.CR3" for i in range(image_count)]
    schedule = paths * duplicates_per_image

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(appender, schedule))

    lines = skip_file.read_text(encoding="utf-8").splitlines()
    # No interleaved/partial lines, no duplicate entries, no missing entries.
    assert sorted(lines) == sorted(str(p) for p in paths)
    assert len(set(lines)) == image_count


def test_resolve_image_files_deduplicates_and_preserves_explicit(tmp_path: Path) -> None:
    """Explicit paths stay first and duplicates discovered via directories are filtered out."""
    folder = tmp_path / "images"
    folder.mkdir()

    explicit = folder / "explicit.cr3"
    explicit.write_text("data")
    duplicate = folder / "shared.jpg"
    duplicate.write_text("data")
    extra = folder / "other.jpg"
    extra.write_text("data")

    result = resolve_image_files(
        [explicit, folder],
        ext_set={".cr3", ".jpg"},
        recursive=False,
    )

    explicit_resolved = explicit.resolve()
    assert result[0] == explicit_resolved
    assert set(result) == {explicit_resolved, duplicate.resolve(), extra.resolve()}
    assert result.count(duplicate.resolve()) == 1


def test_resolve_image_files_recursive_walks_subdirectories(tmp_path: Path) -> None:
    """
    Recursive=True finds nested files; recursive=False stays at the top level.

    The rglob branch had no coverage at all: --recursive silently processing nothing would have
    passed the suite.
    """
    top = tmp_path / "top.cr3"
    top.write_text("x")
    nested = tmp_path / "sub" / "deeper" / "nested.cr3"
    nested.parent.mkdir(parents=True)
    nested.write_text("x")

    flat = resolve_image_files([tmp_path], {".cr3"}, recursive=False)
    deep = resolve_image_files([tmp_path], {".cr3"}, recursive=True)

    assert [p.name for p in flat] == ["top.cr3"]
    assert sorted(p.name for p in deep) == ["nested.cr3", "top.cr3"]


def test_resolve_image_files_keeps_path_when_resolve_fails() -> None:
    """If Path.resolve() raises OSError the original path is used instead of crashing."""
    fake = _ResolveRaisingPath("weird.cr3")
    result = resolve_image_files(cast("list[Path]", [fake]), {".cr3"}, recursive=False)
    assert result == cast("list[Path]", [fake])


def test_resolve_image_files_warns_on_non_file_non_dir(tmp_path: Path) -> None:
    """An input that is neither a file nor a directory is logged and dropped."""
    ghost = tmp_path / "missing.cr3"  # never created
    assert resolve_image_files([ghost], {".cr3"}, recursive=False) == []


def test_apply_skip_file_warns_when_no_files_match(tmp_path: Path) -> None:
    """A non-empty skip list that matches nothing logs a warning and keeps every file."""
    skip_file = tmp_path / "skip.txt"
    skip_file.write_text("other.cr3\n", encoding="utf-8")
    image = tmp_path / "kept.cr3"

    assert apply_skip_file([image], skip_file) == [image]


def test_apply_skip_file_keeps_all_when_skip_list_is_empty(tmp_path: Path) -> None:
    """A comments-only skip file yields no entries, so every file passes through silently."""
    skip_file = tmp_path / "skip.txt"
    skip_file.write_text("# just a comment\n", encoding="utf-8")
    image = tmp_path / "kept.cr3"

    assert apply_skip_file([image], skip_file) == [image]


def test_apply_date_filter_keeps_all_when_window_excludes_nothing(tmp_path: Path) -> None:
    """When every file falls inside the window, nothing is skipped."""
    image = tmp_path / "img.cr3"
    image.write_text("x")
    epoch = datetime(2000, 1, 1, tzinfo=UTC)

    assert apply_date_filter([image], newer_than=epoch) == [image]


def test_make_skip_list_appender_survives_unreadable_and_unwritable_target(tmp_path: Path) -> None:
    """A skip path pointing at a directory: the preload and the append both log and recover."""
    skip_dir = tmp_path / "skip_as_dir"
    skip_dir.mkdir()  # read_text() and open("a") both raise OSError on a directory

    appender = make_skip_list_appender(skip_dir)
    assert appender is not None

    # The write failure is swallowed; calling the appender must not raise.
    appender(tmp_path / "IMG_0001.CR3")


def test_resolve_image_files_skips_an_unreadable_subfolder(tmp_path: Path) -> None:
    """One folder that cannot be listed is skipped; the rest of the tree is still scanned."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "one.jpg").write_bytes(b"x")
    second = tmp_path / "b" / "two.jpg"
    second.write_bytes(b"x")
    real_scandir = os.scandir

    def flaky_scandir(path: str) -> object:
        if os.path.basename(path) == "a":  # noqa: PTH119 - os.walk hands over a str.
            raise PermissionError(13, "share dropped", path)
        return real_scandir(path)

    with patch("os.scandir", side_effect=flaky_scandir):
        found = resolve_image_files([tmp_path], {".jpg"}, recursive=True)

    assert found == [second.resolve()]


def test_resolve_image_files_skips_a_folder_it_cannot_list(tmp_path: Path) -> None:
    """A top folder that fails to list yields nothing instead of raising."""
    denied = PermissionError(13, "denied", str(tmp_path))
    with patch("pathlib.Path.iterdir", side_effect=denied):
        assert resolve_image_files([tmp_path], {".jpg"}, recursive=False) == []


def test_resolve_image_files_skips_an_entry_it_cannot_stat(tmp_path: Path) -> None:
    """An entry whose stat fails is skipped while the other files in the folder are kept."""
    (tmp_path / "bad.jpg").write_bytes(b"x")
    good = tmp_path / "good.jpg"
    good.write_bytes(b"x")
    real_is_file = type(good).is_file

    def flaky_is_file(path: Path) -> bool:
        if path.name == "bad.jpg":
            msg = "stale handle"
            raise OSError(msg)
        return real_is_file(path)

    with patch("pathlib.Path.is_file", flaky_is_file):
        found = resolve_image_files([tmp_path], {".jpg"}, recursive=False)

    assert found == [good.resolve()]


@pytest.mark.parametrize(
    ("appended_to", "level"),
    [("not-yet.txt", "INFO"), ("other.txt", "WARNING"), (None, "WARNING")],
)
def test_load_skip_list_reads_a_missing_file_as_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    appended_to: str | None,
    level: str,
) -> None:
    """
    The first run of the resume recipe has no skip file yet; it skips nothing.

    That is only expected when the run is about to create the file. Any other missing file is most
    likely a typo, which would tag the whole library again, so it is a warning.
    """
    monkeypatch.chdir(tmp_path)
    levels: list[str] = []
    handler = logger.add(lambda message: levels.append(message.record["level"].name), level="INFO")
    try:
        # Relative on one side and absolute on the other: the same file all the same.
        skipped = load_skip_list(
            tmp_path / "not-yet.txt",
            appended_to=Path(appended_to) if appended_to else None,
        )
    finally:
        logger.remove(handler)
    assert skipped == set()
    assert levels == [level]


@pytest.mark.parametrize("recursive", [True, False])
def test_a_folder_scan_skips_resource_forks_nas_thumbnails_and_trash(
    tmp_path: Path,
    *,
    recursive: bool,
) -> None:
    """
    A card or NAS folder holds more than photos.

    macOS ``._`` files carry the photo's extension but no image, and Synology keeps about five
    thumbnails per photo in ``@eaDir``: a recursive run tagged each photo six times. QNAP keeps
    deleted photos in ``@Recycle``.
    """
    photo = tmp_path / "IMG_0001.JPG"
    photo.write_bytes(b"x")
    (tmp_path / "._IMG_0001.JPG").write_bytes(b"x")
    for folder in ("@eaDir/IMG_0001.JPG", ".Trashes/501", "#recycle", "@Recycle"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "thumb_xl.jpg").write_bytes(b"x")
    assert resolve_image_files([tmp_path], {".jpg"}, recursive=recursive) == [photo.resolve()]


@pytest.mark.parametrize(
    "inside",
    [
        "Photos Library.photoslibrary/originals/A",
        "Photos Library.photoslibrary/resources/derivatives/A",
        "iPhoto Library.PhotoLibrary/Thumbnails",
        "Catalog Smart Previews.lrdata/0/00AB",
        "Shoot.cocatalog/Cache/Proxies",
    ],
)
def test_a_recursive_scan_stays_out_of_the_library_of_another_app(
    tmp_path: Path,
    inside: str,
) -> None:
    """
    ``-i ~/Pictures -r`` went into the Photos library, and tagged its originals and its previews.

    A library that the user names is scanned, and so is a photo that only shares the suffix.
    """
    managed = tmp_path / inside
    managed.mkdir(parents=True)
    original = managed / "A1B2.jpg"
    photo = tmp_path / "IMG_1.jpg"
    odd_name = tmp_path / "scan.lrdata"
    for path in (original, photo, odd_name):
        path.write_bytes(b"x")
    library = tmp_path / Path(inside).parts[0]
    extensions = {".jpg", ".lrdata"}

    found = resolve_image_files([tmp_path], extensions, recursive=True)
    named = resolve_image_files([library], extensions, recursive=True)

    assert sorted(found) == sorted([photo.resolve(), odd_name.resolve()])
    assert named == [original.resolve()]


def test_a_hidden_file_named_on_the_command_line_is_still_used(tmp_path: Path) -> None:
    """Only folder scans skip dot names: a file the user names is what they asked for."""
    hidden = tmp_path / ".private.jpg"
    hidden.write_bytes(b"x")
    assert resolve_image_files([hidden], {".jpg"}, recursive=False) == [hidden.resolve()]


def test_a_folder_scan_stats_only_the_files_with_a_wanted_suffix(tmp_path: Path) -> None:
    """The suffix is checked before is_file: a stat per entry is slow on a network share."""
    (tmp_path / "a.cr3").write_text("x")
    (tmp_path / "b.txt").write_text("x")
    (tmp_path / "c.mov").write_text("x")
    stats: list[str] = []
    real_is_file = Path.is_file

    def counting_is_file(path: Path) -> bool:
        stats.append(path.name)
        return real_is_file(path)

    with patch.object(Path, "is_file", counting_is_file):
        found = resolve_image_files([tmp_path], {".cr3"}, recursive=True)

    assert [path.name for path in found] == ["a.cr3"]
    assert "b.txt" not in stats
    assert "c.mov" not in stats


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_recursive_scan_logs_the_symlinked_folder_it_does_not_follow(tmp_path: Path) -> None:
    """A photo missing from a run because it sits behind a symlinked folder can be traced."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "a.cr3").write_text("x")
    library = tmp_path / "library"
    library.mkdir()
    (library / "linked").symlink_to(elsewhere, target_is_directory=True)
    skipped: list[object] = []

    def note(message: Message) -> None:
        if message.record["message"] == "directory_symlink_not_followed":
            skipped.append(message.record["extra"]["path"])

    handler = logger.add(note, level="INFO")
    try:
        found = resolve_image_files([library], {".cr3"}, recursive=True)
    finally:
        logger.remove(handler)

    assert found == []
    assert skipped == [str(library / "linked")]


def test_the_skip_list_appender_starts_a_new_line_after_a_hand_edit(tmp_path: Path) -> None:
    """A list whose last line has no newline keeps that line, and the entry gets its own."""
    skip_file = tmp_path / "processed.txt"
    skip_file.write_text("IMG_0001.CR3", encoding="utf-8")
    appender = make_skip_list_appender(skip_file)
    assert appender is not None

    appender(tmp_path / "IMG_0002.CR3")

    assert skip_file.read_text(encoding="utf-8").splitlines() == [
        "IMG_0001.CR3",
        str(tmp_path / "IMG_0002.CR3"),
    ]


def test_a_full_path_skip_entry_matches_however_it_is_spelled(tmp_path: Path) -> None:
    """A path entry with ``./`` or a doubled separator still names the photo the scan found."""
    photo = tmp_path / "shoot" / "IMG_0001.CR3"
    entries = {f"{tmp_path}/shoot/./IMG_0001.CR3", f"{tmp_path}//shoot//img_0002.cr3"}
    other = tmp_path / "shoot" / "IMG_0002.CR3"

    assert skip_list_matches([photo, other], entries) == {photo, other}


@pytest.mark.parametrize(("listed", "stored"), [("NFC", "NFD"), ("NFD", "NFC")])
def test_a_skip_entry_matches_an_accented_name_in_either_unicode_form(
    listed: Literal["NFC", "NFD"],
    stored: Literal["NFC", "NFD"],
) -> None:
    """An old Mac disk stores é as two characters, and a keyboard types one: both name the photo."""
    by_name = Path(unicodedata.normalize(stored, "/photos/Café 01.jpg"))
    by_path = Path(unicodedata.normalize(stored, "/photos/Zürich/IMG_1.jpg"))
    entries = {
        unicodedata.normalize(listed, entry)
        for entry in ("café 01.jpg", "/photos/Zürich/./IMG_1.jpg")
    }

    assert skip_list_matches([by_name, by_path], entries) == {by_name, by_path}


def test_a_run_and_its_appender_read_one_skip_list_alike(tmp_path: Path) -> None:
    """The appender compared an entry as typed, so it listed a photo again that the run skips."""
    folder = unicodedata.normalize("NFD", str(tmp_path / "Zürich"))
    named = Path(folder, unicodedata.normalize("NFD", "Café 01.jpg"))
    by_path = Path(folder, "IMG_1.jpg")
    new = Path(folder, "IMG_2.jpg")
    lines = ["CAFÉ 01.jpg", "", "# IMG_2.jpg", unicodedata.normalize("NFC", str(by_path))]
    skip_file = tmp_path / "skip.txt"
    skip_file.write_text("\n".join([*lines, ""]), encoding="utf-8-sig")
    appender = make_skip_list_appender(skip_file)
    assert appender is not None

    assert apply_skip_file([named, by_path, new], skip_file) == [new]
    for photo in (named, by_path, new):
        appender(photo)

    assert skip_file.read_text(encoding="utf-8-sig").splitlines() == [*lines, str(new)]


def test_a_skip_list_that_is_not_utf8_is_a_clean_error(tmp_path: Path) -> None:
    """A list saved as Latin-1 ended the run with a traceback."""
    skip_file = tmp_path / "skip.txt"
    skip_file.write_bytes(b"calf\xe9.jpg\n")

    with pytest.raises(DiscoveryError):
        load_skip_list(skip_file)

    appender = make_skip_list_appender(skip_file)
    assert appender is not None
    appender(tmp_path / "a.jpg")
    assert skip_file.read_bytes().endswith(b"a.jpg" + os.linesep.encode())


def test_an_appender_that_cannot_make_its_lock_file_does_not_raise(tmp_path: Path) -> None:
    """The photo is already tagged; the lock's OSError counted it as failed."""
    appender = make_skip_list_appender(tmp_path / "skip.txt")
    assert appender is not None
    with patch("filelock.FileLock.acquire", side_effect=PermissionError("read-only")):
        appender(tmp_path / "a.jpg")
    assert not (tmp_path / "skip.txt").exists()
