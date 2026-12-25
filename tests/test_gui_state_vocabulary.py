"""Tests for the controlled vocabulary and shoot harmonization, as the window reports them."""

import os
from datetime import UTC, datetime
from pathlib import Path

from photo_tagger.gui_state.vocabulary import (
    _MAX_LISTED_DROPPED,
    HarmonizeResult,
    harmonize_sessions,
    harmonize_summary,
    load_vocabulary_file,
    vocabulary_status,
    vocabulary_summary,
)
from photo_tagger.vocabulary import Vocabulary


def _vocabulary() -> Vocabulary:
    """Build a small catalog with one hierarchy, like a Lightroom export gives."""
    return Vocabulary.from_entries(["Animal|Bird|Osprey", "Sunset"])


def test_load_vocabulary_file_reports_an_unusable_file(tmp_path: Path) -> None:
    """Choosing the wrong file is a normal mistake, so it is a message, not an exception."""
    empty = tmp_path / "empty.txt"
    empty.write_text("# only a comment\n", encoding="utf-8")

    vocabulary, error = load_vocabulary_file(empty)

    assert vocabulary is None
    assert "no keywords" in error


def test_load_vocabulary_file_reads_a_keyword_list(tmp_path: Path) -> None:
    """A plain list of terms and paths loads the same way the CLI's --vocabulary does."""
    listing = tmp_path / "keywords.txt"
    listing.write_text("Animal|Bird|Osprey\nSunset\n", encoding="utf-8")

    vocabulary, error = load_vocabulary_file(listing)

    assert error == ""
    assert vocabulary is not None
    assert vocabulary.match("ospreys") == "Osprey"


def test_vocabulary_status_describes_each_state(tmp_path: Path) -> None:
    """The label under the picker says what is in force, including why a file was refused."""
    assert "No vocabulary" in vocabulary_status(None, None)
    assert vocabulary_status(tmp_path / "k.txt", None, "broken file") == "broken file"
    loaded = vocabulary_status(tmp_path / "k.txt", _vocabulary())
    assert "4 keywords" in loaded  # Animal, Bird, Osprey, Sunset
    assert "k.txt" in loaded


def test_vocabulary_summary_is_silent_when_nothing_changed() -> None:
    """A vocabulary the batch already fits has nothing to report."""
    assert vocabulary_summary(0, {}) == ""


def test_vocabulary_summary_reports_rewrites_and_rejections() -> None:
    """The summary is what tells you whether the vocabulary needs a new keyword."""
    summary = vocabulary_summary(3, {"Tractor": 4, "Barn": 1})
    assert "3 keywords rewritten" in summary
    assert "2 keywords dropped" in summary
    assert "Tractor, Barn" in summary  # most frequent first


def test_vocabulary_summary_caps_the_named_terms() -> None:
    """Naming every rejection would fill the status bar; the log keeps the full list."""
    dropped = {f"Term{index}": 10 - index for index in range(8)}
    summary = vocabulary_summary(0, dropped)
    assert "8 keywords dropped" in summary
    # Five names, then an ellipsis, which is six comma-separated pieces.
    assert summary.count(",") == _MAX_LISTED_DROPPED
    assert "..." in summary


def _photo(path: Path, minutes: int) -> Path:
    """Create a file whose mtime sits *minutes* into a fixed morning, for session grouping."""
    path.write_text("x")
    stamp = datetime(2026, 5, 1, 9, 0, tzinfo=UTC).timestamp() + minutes * 60
    os.utime(path, (stamp, stamp))
    return path


def test_harmonize_sessions_is_off_for_a_zero_gap(tmp_path: Path) -> None:
    """Zero minutes means every photo stands on its own, exactly as before."""
    photo = _photo(tmp_path / "a.jpg", 0)
    assert harmonize_sessions({photo: ["Osprey"]}, gap_minutes=0) == HarmonizeResult()


def test_harmonize_sessions_makes_one_shoot_agree_with_itself(tmp_path: Path) -> None:
    """Two frames of one bird stop landing in the catalog as two keywords."""
    first = _photo(tmp_path / "a.jpg", 0)
    second = _photo(tmp_path / "b.jpg", 3)
    third = _photo(tmp_path / "c.jpg", 6)

    result = harmonize_sessions(
        {first: ["Osprey"], second: ["Osprey"], third: ["Ospreys"]},
        gap_minutes=30,
    )

    assert result.sessions == 1
    # Only the odd one out changed, onto the spelling the shoot used most.
    assert result.keywords == {str(third): ["Osprey"]}


def test_harmonize_sessions_keeps_separate_shoots_apart(tmp_path: Path) -> None:
    """A shoot two hours later is a different shoot, and settles its own wording."""
    morning = _photo(tmp_path / "a.jpg", 0)
    morning_two = _photo(tmp_path / "b.jpg", 4)
    evening = _photo(tmp_path / "c.jpg", 300)

    result = harmonize_sessions(
        {morning: ["Sunrise"], morning_two: ["Sunrise"], evening: ["Sunsets"]},
        gap_minutes=60,
    )

    # The evening frame is alone in its session, so its own spelling is the majority.
    assert (result.sessions, result.keywords) == (2, {})


def test_harmonize_sessions_changes_only_the_photos_asked_for(tmp_path: Path) -> None:
    """The rest of the shoot votes, so a retried photo joins it, but keeps its own keywords."""
    first = _photo(tmp_path / "a.jpg", 0)
    second = _photo(tmp_path / "b.jpg", 3)
    retried = _photo(tmp_path / "c.jpg", 6)
    outlier = _photo(tmp_path / "d.jpg", 9)
    evening = _photo(tmp_path / "e.jpg", 300)
    keywords = {
        first: ["Osprey"],
        second: ["Osprey"],
        retried: ["Ospreys"],
        outlier: ["Ospreys"],
        evening: ["Sunset"],
    }
    keywords[_photo(tmp_path / "f.jpg", 12)] = ["Osprey"]

    result = harmonize_sessions(keywords, gap_minutes=30, only={retried})

    # The outlier would change too in a run of its own, and the evening is another shoot.
    assert (result.sessions, result.keywords) == (1, {str(retried): ["Osprey"]})


def test_harmonize_sessions_leaves_a_term_of_the_vocabulary_where_it_is(tmp_path: Path) -> None:
    """One bird in a shoot of machines went to the machines, against the user's own file."""
    bird, *machines = (_photo(tmp_path / f"{index}.jpg", index) for index in range(3))
    vocabulary = Vocabulary.from_entries(["Animal|Bird|Crane", "Machine|Construction|Crane"])
    keywords = {bird: ["Crane<Bird<Animal"]}
    keywords |= {machine: ["Crane<Construction<Machine"] for machine in machines}

    result = harmonize_sessions(keywords, gap_minutes=30, user_vocabulary=vocabulary)

    assert (result.sessions, result.keywords) == (1, {})


def test_harmonize_summary_describes_each_outcome() -> None:
    """The status line has to say something useful whether or not anything moved."""
    assert "generate some photos first" in harmonize_summary(HarmonizeResult())
    assert "already agreed" in harmonize_summary(HarmonizeResult(sessions=2))
    changed = HarmonizeResult(keywords={"/a.jpg": ["Osprey"]}, sessions=3)
    summary = harmonize_summary(changed)
    assert "3 shoots" in summary
    assert "1 photo" in summary


def test_harmonize_sessions_skips_a_shoot_with_nothing_generated(tmp_path: Path) -> None:
    """A shoot whose photos carry no keywords has nothing to agree on, and is left alone."""
    photo = _photo(tmp_path / "a.jpg", 0)

    result = harmonize_sessions({photo: []}, gap_minutes=30)

    assert (result.sessions, result.keywords) == (1, {})
