"""Tests for the connection header: the providers, the models, the languages, and the report."""

from photo_tagger.diagnostics import CheckResult
from photo_tagger.gui_state.connection import (
    OUTPUT_LANGUAGE_SUGGESTIONS,
    check_results_html,
    rank_vision_models,
)
from photo_tagger.providers import PROVIDER_LABELS, PROVIDER_NAMES


def test_rank_vision_models_surfaces_likely_first_without_dropping_any() -> None:
    """Likely vision models sort first; every input model is still present."""
    models = ["llama3", "qwen3-vl-30b", "gpt-4o", "llava-7b"]
    ranked = rank_vision_models(models)
    assert ranked[:2] == ["qwen3-vl-30b", "llava-7b"]
    assert set(ranked) == set(models)


def test_check_results_html_marks_each_check_and_escapes_its_text() -> None:
    """A passed and a failed check each get their mark, and an error with markup stays text."""
    rendered = check_results_html(
        [
            CheckResult("ExifTool", ok=True, detail="13.10"),
            CheckResult("Model", ok=False, detail="<none> served"),
        ],
    )
    first, second = rendered.split("<br><br>")
    assert "&#10004;" in first
    assert "<b>ExifTool</b>" in first
    assert "&#10008;" in second
    assert "&lt;none&gt; served" in second


def test_check_results_html_is_empty_without_checks() -> None:
    """No checks render to nothing, rather than a stray separator."""
    assert check_results_html([]) == ""


def test_provider_labels_cover_every_provider() -> None:
    """Every backend name has a display label and they are distinct."""
    assert set(PROVIDER_LABELS) == set(PROVIDER_NAMES)
    assert len(set(PROVIDER_LABELS.values())) == len(PROVIDER_NAMES)


def test_output_language_suggestions_start_with_the_default() -> None:
    """The menu builder relies on the default language leading the suggestion list."""
    from photo_tagger.config import DEFAULT_OUTPUT_LANGUAGE  # noqa: PLC0415

    assert OUTPUT_LANGUAGE_SUGGESTIONS[0] == DEFAULT_OUTPUT_LANGUAGE
    # The values reach the prompt verbatim, so the list must stay in English regardless of the
    # UI language; the GUI translates the labels at display time only.
    assert "Brazilian Portuguese" in OUTPUT_LANGUAGE_SUGGESTIONS


def test_url_carries_credentials_finds_a_user_or_password() -> None:
    """Saving such a URL puts the password in the config file, so the window says so."""
    from photo_tagger.gui_state.connection import url_carries_credentials  # noqa: PLC0415

    assert url_carries_credentials("https://user:secret@gw.example/v1")
    assert url_carries_credentials("https://user@gw.example/v1")
    assert not url_carries_credentials("https://gw.example/v1")
    assert not url_carries_credentials(None)
    assert not url_carries_credentials("http://[::1")
    # A gateway's key in the query is as much a secret; an ordinary parameter is not.
    assert url_carries_credentials("https://gw.example/v1?api-key=sk-123")
    assert url_carries_credentials("https://gw.example/v1?access_token=abc")
    assert not url_carries_credentials("https://gw.example/v1?api-version=2024-01-01")
    assert not url_carries_credentials("https://gw.example/v1?key=")
