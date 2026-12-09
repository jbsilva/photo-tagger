"""Tests for the domain exceptions."""

from photo_tagger.errors import BatchError
from photo_tagger.pipeline import BatchTotals


def test_a_batch_error_says_how_the_batch_ended_in_one_line() -> None:
    """Its text was the repr of the whole totals, every file path included, in each log line."""
    failed = BatchTotals(total_files=3, success=1, failed_files=["/p/a.jpg", "/p/b.jpg"])
    assert str(BatchError(failed)) == "2 of 3 photo(s) failed"
    stopped = BatchTotals(total_files=3, success=1, failed_files=["/p/b.jpg"], interrupted=True)
    assert str(BatchError(stopped)) == "interrupted with 2 of 3 photo(s) done"
    assert str(BatchError()) == "the batch did not finish"
