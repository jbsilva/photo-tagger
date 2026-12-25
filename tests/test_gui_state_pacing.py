"""Tests for the status-bar lines about pacing rests."""

from photo_tagger.gui_state.pacing import pacing_status_text, pacing_summary
from photo_tagger.gui_state.text import MIXED_SCRIPT_MARK
from photo_tagger.pacing import PacingPlan


def test_pacing_status_text_says_why_the_run_stopped() -> None:
    """A battery rest names the charge it waits for; a duty rest names the share it works."""
    battery = pacing_status_text("battery", 900.0, duty_percent=100, resume_percent=45)
    assert battery == "Resting up to 15:00 so the battery charges back to 45%."
    duty = pacing_status_text("duty", 257.0, duty_percent=70, resume_percent=0)
    assert duty == "Resting 4:17: this run works 70% of the time."


_BOTH_REASONS = 2  # one line for the duty cycle, one for the battery


def test_pacing_summary_describes_a_plan_that_never_rests() -> None:
    """With nothing asked for, the summary says the run does not stop."""
    assert pacing_summary(PacingPlan()) == "Left as it is, a run works flat out."


def test_pacing_summary_turns_a_duty_cycle_into_minutes() -> None:
    """A percentage does not say how long a run stops for, so the summary works it out."""
    summary = pacing_summary(PacingPlan(duty_percent=90, work_seconds=600))
    assert summary == (
        "Works 90% of the time: about 1 minute of rest after every 10 minutes of work."
    )


def test_pacing_summary_reports_a_rest_too_short_to_matter() -> None:
    """A duty cycle set close to 100 earns seconds, and saying so is the point."""
    summary = pacing_summary(PacingPlan(duty_percent=99, work_seconds=600))
    assert "about 6 seconds of rest" in summary


def test_pacing_summary_describes_the_battery_floor() -> None:
    """The battery half names the charge it waits for and the cap on the wait."""
    plan = PacingPlan(battery_floor=30, battery_resume=60, max_pause_seconds=900)
    assert pacing_summary(plan) == (
        "Whenever the battery falls to 30%, rests until it is back to 60%, for at most 15 minutes."
    )


def test_pacing_summary_covers_both_reasons_at_once() -> None:
    """A plan that rests for both reasons describes both, one per line."""
    plan = PacingPlan(duty_percent=70, battery_floor=30, work_seconds=600)
    lines = pacing_summary(plan).split("\n")
    assert len(lines) == _BOTH_REASONS
    assert lines[0].startswith("Works 70% of the time")
    assert lines[1].startswith("Whenever the battery falls to 30%")


def test_pacing_summary_flags_a_floor_near_full() -> None:
    """A floor up in the nineties is kept and flagged, since it rests after nearly every window."""
    summary = pacing_summary(PacingPlan(battery_floor=95))
    assert "falls to 95%" in summary
    assert summary.splitlines()[-1].startswith(MIXED_SCRIPT_MARK)


def test_pacing_summary_leaves_an_ordinary_floor_unflagged() -> None:
    """A floor anyone would use carries no warning at all."""
    assert MIXED_SCRIPT_MARK not in pacing_summary(PacingPlan(battery_floor=30))
