"""Tests for the folder watcher behind ``photo-tagger watch``."""

import os
import time
from pathlib import Path

import pytest
from loguru import logger

from photo_tagger.watch import (
    MAX_PHOTO_RETRIES,
    PhotoRetries,
    _PollState,
    _settled_files,
    watch_batches,
)


def _make_photo(path: Path, *, age_seconds: float = 10.0, content: str = "x") -> Path:
    """Create a photo whose mtime is *age_seconds* in the past, so it counts as settled."""
    path.write_text(content)
    stamp = time.time() - age_seconds
    os.utime(path, (stamp, stamp))
    return path


def test_watch_yields_photos_that_were_already_there(tmp_path: Path) -> None:
    """Pointing at a folder that has waited all afternoon tags it, rather than ignoring it."""
    first = _make_photo(tmp_path / "a.jpg")
    second = _make_photo(tmp_path / "b.jpg")

    batches = list(watch_batches([tmp_path], "jpg", interval_seconds=0, max_polls=2))

    assert batches == [[first, second]]


def test_watch_yields_each_photo_once(tmp_path: Path) -> None:
    """A photo already tagged in an earlier batch is not offered again."""
    _make_photo(tmp_path / "a.jpg")
    new_photo: list[Path] = []

    seen: list[list[Path]] = []
    for batch in watch_batches(
        [tmp_path],
        "jpg",
        interval_seconds=0,
        settle_seconds=0,
        max_polls=4,
    ):
        seen.append(batch)
        if not new_photo:
            new_photo.append(_make_photo(tmp_path / "b.jpg"))

    assert seen == [[tmp_path / "a.jpg"], [tmp_path / "b.jpg"]]


@pytest.mark.parametrize(("delay", "offers"), [(0.0, 2), (3600.0, 1)])
def test_a_photo_handed_back_is_offered_again_after_the_delay(
    tmp_path: Path,
    delay: float,
    offers: int,
) -> None:
    """A batch that could not run hands its photos back; they return once the delay is over."""
    photo = _make_photo(tmp_path / "a.jpg")
    watcher = watch_batches(
        [tmp_path],
        "jpg",
        interval_seconds=0,
        settle_seconds=0,
        max_polls=5,
        retry_delay_seconds=delay,
    )
    seen: list[list[Path]] = []
    for batch in watcher:
        seen.append(batch)
        if len(seen) == 1:
            watcher.retry_later(batch)

    assert seen == [[photo]] * offers


def test_a_photo_that_always_fails_waits_longer_each_time_and_is_then_given_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each try can be a paid model call, so a hopeless photo must not be tried for ever."""
    clock = 0.0
    monkeypatch.setattr("photo_tagger.watch.time.monotonic", lambda: clock)
    photo, other = Path("a.jpg"), Path("b.jpg")
    retries = PhotoRetries()
    waits: list[float | None] = []

    for _ in range(MAX_PHOTO_RETRIES):
        assert retries.failed([photo]) == []
        waits.append(retries.seconds_to_next())
        assert retries.take_due() == []
        clock += waits[-1] or 0
        assert retries.take_due() == [photo]

    assert waits == [300, 600, 1200, 2400, 3600, 3600, 3600, 3600]
    # One photo out of tries takes nothing from another.
    assert retries.failed([photo, other]) == [photo]
    assert retries.seconds_to_next() == 300  # noqa: PLR2004 - the other's first wait


def test_a_photo_that_only_let_others_go_first_is_due_at_once() -> None:
    """It waited its turn already: another five minutes would be for nothing."""
    photo, other = Path("a.jpg"), Path("b.jpg")
    retries = PhotoRetries()

    retries.later([photo], seconds=0)
    retries.later([other])

    assert retries.take_due() == [photo]


def test_a_photo_that_no_longer_waits_starts_over_at_its_next_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It was tagged in between, so what failed before then says nothing about it now."""
    monkeypatch.setattr("photo_tagger.watch.time.monotonic", lambda: 0.0)
    tagged, waiting = Path("a.jpg"), Path("b.jpg")
    retries = PhotoRetries(delay_seconds=0)
    retries.failed([tagged])
    assert retries.take_due() == [tagged]
    retries.failed([waiting])

    retries.forget_done()

    assert retries.failed([waiting] * (MAX_PHOTO_RETRIES - 1)) == []
    assert retries.failed([tagged] * MAX_PHOTO_RETRIES) == []
    assert retries.failed([tagged, waiting]) == [tagged, waiting]


def test_a_new_file_under_an_old_name_starts_with_all_its_retries(tmp_path: Path) -> None:
    """The count outlived the photo it was for: a camera reuses names, and the table only grew."""
    photo = _make_photo(tmp_path / "a.jpg")
    watcher = watch_batches(
        [tmp_path],
        "jpg",
        interval_seconds=0,
        settle_seconds=0,
        retry_delay_seconds=0,
        max_polls=8,
    )
    assert next(watcher) == [photo]
    assert watcher.retry_failed([photo]) == []
    assert next(watcher) == [photo]
    assert watcher.retry_failed([photo]) == []
    assert watcher._retries._tries == {photo: 2}  # noqa: SLF001 - counted across its own retries

    assert next(watcher) == [photo]  # and this time it is tagged
    list(watcher)

    assert watcher._retries._tries == {}  # noqa: SLF001


def test_watch_waits_for_a_file_to_stop_changing(tmp_path: Path) -> None:
    """A photo still being copied is left alone until its size and mtime hold still."""
    growing = tmp_path / "copying.jpg"
    _make_photo(growing, content="partial")
    state = _PollState()
    now = time.time()

    assert _settled_files([growing], state, settle_seconds=1.0, now=now) == []

    _make_photo(growing, content="partial plus more")
    assert _settled_files([growing], state, settle_seconds=1.0, now=now) == []

    # Seen changing, it is being written: an old mtime proves nothing, so it holds still first.
    assert _settled_files([growing], state, settle_seconds=1.0, now=now) == []
    assert _settled_files([growing], state, settle_seconds=1.0, now=now + 1.0) == [growing]


def test_a_photo_copied_in_during_the_watch_waits_however_old_its_mtime(tmp_path: Path) -> None:
    """A copy keeps the camera's mtime, hours old, while it is still being written."""
    copied = _make_photo(tmp_path / "copied.jpg", age_seconds=3600.0)
    state = _PollState()
    clock = 100.0

    assert _settled_files([], state, settle_seconds=5.0, now=time.time(), clock=clock) == []
    now = time.time()
    assert _settled_files([copied], state, settle_seconds=5.0, now=now, clock=clock + 1) == []
    assert _settled_files([copied], state, settle_seconds=5.0, now=now, clock=clock + 2) == []
    assert _settled_files([copied], state, settle_seconds=5.0, now=now, clock=clock + 6) == [copied]


def test_watch_waits_for_a_freshly_written_file_to_age(tmp_path: Path) -> None:
    """Two identical polls are not enough when the file was written a moment ago."""
    fresh = _make_photo(tmp_path / "fresh.jpg", age_seconds=0.0)
    state = _PollState()
    now = time.time()

    assert _settled_files([fresh], state, settle_seconds=30.0, now=now) == []
    assert _settled_files([fresh], state, settle_seconds=30.0, now=now) == []
    # The same file, checked far enough in the future, is settled.
    assert _settled_files([fresh], state, settle_seconds=30.0, now=now + 60) == [fresh]


def test_watch_tags_a_file_stamped_in_the_future(tmp_path: Path) -> None:
    """
    A clock ahead of ours must not park a photo forever, nor bypass settle_seconds immediately.

    Cameras, card readers and NAS boxes stamp files in the future when their clock runs fast. For
    those files, settle_seconds is measured from how long the fingerprint itself stays unchanged.
    """
    ahead = _make_photo(tmp_path / "ahead.jpg", age_seconds=-300.0)
    state = _PollState()
    now = time.time()

    assert _settled_files([ahead], state, settle_seconds=30.0, now=now) == []
    # Still within settle_seconds of first observation: keep waiting.
    assert _settled_files([ahead], state, settle_seconds=30.0, now=now + 10.0) == []
    # After staying unchanged for settle_seconds, the future-stamped file settles.
    assert _settled_files([ahead], state, settle_seconds=30.0, now=now + 30.0) == [ahead]


@pytest.mark.parametrize("dropped_at", [3, 4])
def test_watch_never_yields_a_file_twice_after_its_share_comes_back(
    tmp_path: Path,
    dropped_at: int,
) -> None:
    """
    A share that drops for a while must not have all of its photos tagged again.

    Linux leaves the mount point, an empty folder, so the photos look deleted. Another root stays
    readable meanwhile. The batch wrote into the photo, as --embed-in-photo does, and the share may
    drop before any poll sees the photo with its new size.
    """
    share = tmp_path / "share"
    unmounted = tmp_path / "unmounted"
    steady = tmp_path / "steady"
    share.mkdir()
    steady.mkdir()
    photo = _make_photo(share / "a.jpg")
    other = _make_photo(steady / "b.jpg")
    step = 0

    def _stop() -> bool:
        nonlocal step
        step += 1
        if step == dropped_at:
            share.rename(unmounted)
            share.mkdir()
        elif step == 7:  # noqa: PLR2004 - and back as it was
            share.rmdir()
            unmounted.rename(share)
        return step > 10  # noqa: PLR2004 - bounded poll count

    batches: list[list[Path]] = []
    for batch in watch_batches(
        [share, steady],
        "jpg",
        interval_seconds=0,
        settle_seconds=0,
        should_stop=_stop,
    ):
        batches.append(batch)
        _make_photo(photo, content="x and its new keywords")

    assert batches == [sorted([photo, other])]


def test_watch_tags_a_new_photo_that_reuses_the_name_of_one_moved_away(tmp_path: Path) -> None:
    """A second card brings its own IMG_0001.jpg, which the watch ignored for as long as it ran."""
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    photo = _make_photo(inbox / "IMG_0001.jpg")
    step = 0

    def _stop() -> bool:
        nonlocal step
        step += 1
        if step == 4:  # noqa: PLR2004 - tagged, so the user files it in the library
            photo.rename(tmp_path / "filed.jpg")
        elif step == 6:  # noqa: PLR2004 - the next card has a photo of that name
            _make_photo(photo, content="another photo")
        return step > 10  # noqa: PLR2004 - bounded poll count

    batches = list(
        watch_batches(
            [inbox],
            "jpg",
            interval_seconds=0,
            settle_seconds=0,
            should_stop=_stop,
        ),
    )

    assert batches == [[photo], [photo]]


def test_a_new_photo_does_not_wait_out_the_retry_of_the_one_before_it(tmp_path: Path) -> None:
    """The photo that failed is gone, and its long wait and its count of tries go with it."""
    photo = _make_photo(tmp_path / "a.jpg")
    step = 0

    def _stop() -> bool:
        nonlocal step
        step += 1
        if step == 4:  # noqa: PLR2004 - between the failure and its retry
            photo.unlink()
        elif step == 6:  # noqa: PLR2004
            _make_photo(photo, content="another photo")
        return step > 10  # noqa: PLR2004 - bounded poll count

    watcher = watch_batches(
        [tmp_path],
        "jpg",
        interval_seconds=0,
        settle_seconds=0,
        should_stop=_stop,
        retry_delay_seconds=3600,
    )
    assert next(watcher) == [photo]
    watcher.retry_failed([photo])

    assert list(watcher) == [[photo]]
    assert watcher._retries._tries == {}  # noqa: SLF001 - or the new photo starts with fewer tries


def test_a_new_photo_that_arrives_as_a_retry_falls_due_has_all_its_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The retry forgot the old photo first, so its count stayed for the new one."""
    clock = 0.0
    monkeypatch.setattr("photo_tagger.watch.time.monotonic", lambda: clock)
    photo = _make_photo(tmp_path / "a.jpg")
    step = 0

    def _stop() -> bool:
        nonlocal clock, step
        step += 1
        if step == 4:  # noqa: PLR2004 - the photo that failed goes away
            photo.unlink()
        elif step == 6:  # noqa: PLR2004 - and the next one comes just as the wait is over
            _make_photo(photo, content="another photo")
            clock = 3600.0
        return step > 10  # noqa: PLR2004 - bounded poll count

    watcher = watch_batches(
        [tmp_path],
        "jpg",
        interval_seconds=0,
        settle_seconds=0,
        should_stop=_stop,
        retry_delay_seconds=3600,
    )
    assert next(watcher) == [photo]
    watcher.retry_failed([photo])

    assert next(watcher) == [photo]
    assert watcher._retries._tries == {}  # noqa: SLF001 - or the new photo starts with fewer tries


def test_watch_skips_a_file_that_vanishes_between_listing_and_stat(tmp_path: Path) -> None:
    """A path deleted mid-poll is dropped rather than raising."""
    state = _PollState()
    assert _settled_files([tmp_path / "gone.jpg"], state, settle_seconds=0.0, now=time.time()) == []
    assert state.fingerprints == {}


def test_watch_stops_tracking_a_file_once_it_is_yielded(tmp_path: Path) -> None:
    """The fingerprint map holds only what is still pending, not everything ever seen."""
    photo = _make_photo(tmp_path / "a.jpg")
    state = _PollState()
    now = time.time()

    _settled_files([photo], state, settle_seconds=1.0, now=now)
    assert photo in state.fingerprints

    assert _settled_files([photo], state, settle_seconds=1.0, now=now) == [photo]
    assert state.fingerprints == {}
    assert set(state.seen) == {photo}


def test_watch_honours_the_extension_filter_and_recursion(tmp_path: Path) -> None:
    """Only matching extensions are offered, and subfolders only with recursive=True."""
    _make_photo(tmp_path / "keep.jpg")
    _make_photo(tmp_path / "skip.txt")
    nested = tmp_path / "sub"
    nested.mkdir()
    _make_photo(nested / "deep.jpg")

    flat = list(watch_batches([tmp_path], "jpg", interval_seconds=0, max_polls=2))
    assert flat == [[tmp_path / "keep.jpg"]]

    deep = list(
        watch_batches([tmp_path], "jpg", recursive=True, interval_seconds=0, max_polls=2),
    )
    assert deep == [[tmp_path / "keep.jpg", nested / "deep.jpg"]]


@pytest.mark.skipif(os.name == "nt", reason="symlinks need privileges on Windows")
def test_a_long_watch_names_a_folder_it_leaves_out_once(tmp_path: Path) -> None:
    """One line at every poll is 17,000 a day, and the lines about photos get lost among them."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    inbox = tmp_path / "inbox"
    inbox.mkdir()
    (inbox / "linked").symlink_to(elsewhere, target_is_directory=True)
    messages: list[str] = []
    handler = logger.add(lambda line: messages.append(line.record["message"]), level="INFO")
    try:
        list(watch_batches([inbox], "jpg", recursive=True, interval_seconds=0, max_polls=5))
    finally:
        logger.remove(handler)

    assert messages == ["directory_symlink_not_followed"]


def test_watch_sleeps_between_polls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The interval applies between polls, not before the first one."""
    _make_photo(tmp_path / "a.jpg")
    slept: list[float] = []
    monkeypatch.setattr("photo_tagger.watch.time.sleep", slept.append)

    list(watch_batches([tmp_path], "jpg", interval_seconds=7.5, max_polls=3))

    assert slept == [7.5, 7.5]


def test_watch_stops_when_asked(tmp_path: Path) -> None:
    """A caller with a Stop button ends the watch at the next poll instead of running forever."""
    _make_photo(tmp_path / "a.jpg")
    stopped: list[bool] = []

    seen: list[list[Path]] = []
    # No max_polls: only the predicate ends this loop, which is how the GUI runs it.
    for batch in watch_batches(
        [tmp_path],
        "jpg",
        interval_seconds=0,
        should_stop=lambda: bool(stopped),
    ):
        seen.append(batch)
        stopped.append(True)

    assert seen == [[tmp_path / "a.jpg"]]


def test_watch_cuts_the_wait_short_when_asked_to_stop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The wait is taken in slices, so stopping does not have to sit out a whole interval."""
    _make_photo(tmp_path / "a.jpg")
    slept: list[float] = []
    stop = False

    def fake_sleep(seconds: float) -> None:
        nonlocal stop
        slept.append(seconds)
        stop = True  # asked to stop one slice into the wait

    monkeypatch.setattr("photo_tagger.watch.time.sleep", fake_sleep)

    list(watch_batches([tmp_path], "jpg", interval_seconds=30.0, should_stop=lambda: stop))

    assert slept == [0.2]  # one slice, not the full 30 seconds


def test_watch_waits_the_whole_interval_while_running(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A watcher nobody has stopped still sleeps the full interval, one slice at a time."""
    _make_photo(tmp_path / "a.jpg")
    slept: list[float] = []
    monkeypatch.setattr("photo_tagger.watch.time.sleep", slept.append)

    list(
        watch_batches(
            [tmp_path],
            "jpg",
            interval_seconds=0.5,
            max_polls=2,
            should_stop=lambda: False,
        ),
    )

    assert slept == [0.2, 0.2, pytest.approx(0.1)]
