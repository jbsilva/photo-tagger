"""Tests for the zoom steps and scroll anchoring of the full-size viewer."""

import pytest

from photo_tagger.gui_state.viewer import (
    MAX_ZOOM,
    MAX_ZOOMED_PIXELS,
    MIN_ZOOM,
    ZOOM_STEP,
    anchored_scroll,
    clamp_zoom,
    fit_zoom,
    step_zoom,
    zoom_label,
)


def test_fit_zoom_scales_a_large_photo_down_to_the_viewport() -> None:
    """The tighter of the two axes decides, so the whole photo lands inside the window."""
    half = 0.5
    assert fit_zoom((4000, 3000), (2000, 2000)) == half
    assert fit_zoom((3000, 4000), (2000, 2000)) == half


def test_fit_zoom_never_upscales_a_small_photo() -> None:
    """A photo smaller than the window shows at its own size rather than blurred up to fill it."""
    assert fit_zoom((320, 240), (2000, 2000)) == 1.0


def test_fit_zoom_falls_back_on_a_degenerate_size() -> None:
    """A failed decode or a window without a layout yet reads as 1:1, not a division by zero."""
    assert fit_zoom((0, 0), (800, 600)) == 1.0
    assert fit_zoom((800, 600), (0, 0)) == 1.0


def test_step_zoom_moves_one_notch_each_way() -> None:
    """A notch in and a notch out are inverses, so the zoom returns to where it started."""
    assert step_zoom(1.0, 1) == ZOOM_STEP
    assert step_zoom(1.0, -1) == pytest.approx(1 / ZOOM_STEP)
    assert step_zoom(step_zoom(1.0, 1), -1) == pytest.approx(1.0)
    assert step_zoom(step_zoom(1.0, 0.5), 0.5) == pytest.approx(ZOOM_STEP)
    assert step_zoom(1.0, 0) == 1.0


def test_clamp_zoom_holds_the_range() -> None:
    """Any factor asked for lands inside the limits, however long a zoom key is held."""
    assert clamp_zoom(0.0, (400, 300)) == MIN_ZOOM
    assert clamp_zoom(1000.0, (400, 300)) == MAX_ZOOM
    assert clamp_zoom(1.0, (400, 300)) == 1.0


def test_clamp_zoom_caps_the_pixels_of_a_large_picture() -> None:
    """At 8:1 the picture of a 3200 px decode took 1.6 GB of memory."""
    width, height = 3200, 2400
    zoom = clamp_zoom(MAX_ZOOM, (width, height))
    assert 1.0 < zoom < MAX_ZOOM
    assert width * zoom * height * zoom == pytest.approx(MAX_ZOOMED_PIXELS)


def test_zoom_label_reads_as_a_percentage() -> None:
    """The toolbar shows whole percent, rounded."""
    assert zoom_label(1.0) == "100%"
    assert zoom_label(0.336) == "34%"
    assert zoom_label(8.0) == "800%"


def test_anchored_scroll_keeps_the_viewport_centered() -> None:
    """Zooming in doubles the offset of what was centered, plus half a viewport of new image."""
    assert anchored_scroll(100, 400, 2.0) == 400  # noqa: PLR2004 - 2*100 + 1*400/2
    # Unchanged zoom must not move the view at all.
    assert anchored_scroll(137, 400, 1.0) == 137  # noqa: PLR2004 - the same scroll position


def test_anchored_scroll_clamps_below_zero() -> None:
    """Zooming out far enough asks for a negative offset; a scrollbar has no such position."""
    assert anchored_scroll(0, 400, 0.25) == 0
