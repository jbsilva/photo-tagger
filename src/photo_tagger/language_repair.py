"""
Ask the model again when its answer mixed writing systems (``--repair-language``).

The CLI pipeline and the GUI worker call the model differently (the pipeline with its sampling
settings and its batch usage, the window with neither), so each passes the one call it makes, with
the photo already prepared, as *ask*. Everything else, what to ask, which answer to keep, and what
the photo then costs, lives here once.
"""

from collections.abc import Callable
from enum import StrEnum
from typing import TYPE_CHECKING

from loguru import logger

from photo_tagger.config import build_repair_prompt
from photo_tagger.models import InferenceResult
from photo_tagger.providers import redact_urls_in
from photo_tagger.script_guard import find_in_result, scripts_in


if TYPE_CHECKING:
    from photo_tagger.config import MediaKind


# Two writing systems in one answer make it mixed, tied or not.
_MIXED = 2

# One model call for the photo at hand, given the prompt to send with it.
type Ask = Callable[[str], InferenceResult]
# What of an answer reaches the file: the pipeline drops keywords (the vocabulary, the cap) after
# the model answers, and only what is written decides whether an answer is mixed.
type Projection = Callable[[InferenceResult], InferenceResult]


def _as_is(result: InferenceResult) -> InferenceResult:
    """Return *result* unchanged: with no projection, all of an answer is written."""
    return result


class RepairStatus(StrEnum):
    """What a repair did, so a caller can count it and decide whether to cache the answer."""

    NOT_NEEDED = "not-needed"  # the answer was in one script, so nothing was asked
    FAILED = "failed"  # the call raised: the original answer stands
    MIXED_AGAIN = "mixed-again"  # the call answered, mixed again: the original answer stands
    FIXED = "fixed"  # the call answered in one script, and that answer replaces the original

    @property
    def answered(self) -> bool:
        """Whether a repair call came back with an answer, which is a call to count and pay."""
        return self in {RepairStatus.MIXED_AGAIN, RepairStatus.FIXED}


def repair_mixed_script(  # noqa: PLR0913 - the answer and the call and four independent settings.
    inference: InferenceResult,
    ask: Ask,
    *,
    output_language: str,
    file_name: str,
    as_written: Projection = _as_is,
    api_key: str | None = None,
    media: MediaKind = "photo",
) -> tuple[InferenceResult, RepairStatus]:
    """
    Ask once more, in place, when *inference* mixes writing systems, and keep the better answer.

    Only the same agent and the same image: the question that decides the right fix is whether the
    photo shows that text, which no text-only pass can answer. A failed repair keeps the original,
    because a photo tagged imperfectly still beats one not tagged. So does a repair that comes back
    mixed again, with no third try: the original is the answer the photo was flagged on, so what the
    person reviews is what the check found. The answer kept carries what both calls cost.

    Every check looks at *as_written* of an answer: a foreign keyword that the cap drops anyway
    neither starts a repair nor sinks one. The answer kept is still whole, for the cache.
    """
    finding = find_in_result(as_written(inference))
    if finding is None:
        return inference, RepairStatus.NOT_NEEDED
    logger.info("foreign_script_repair_started", file=file_name, terms=finding.terms)
    prompt = build_repair_prompt(
        title=inference.title,
        description=inference.description,
        keywords=inference.keywords,
        terms=finding.terms,
        output_language=output_language,
        media=media,
    )
    try:
        repaired = ask(prompt)
    except Exception as exc:  # noqa: BLE001 - a failed repair must not cost the photo its tags.
        # The model call's error can quote the request URL, key and all.
        logger.warning(
            "foreign_script_repair_failed",
            file=file_name,
            error=redact_urls_in(str(exc), api_key=api_key),
        )
        return inference, RepairStatus.FAILED
    rejected = _rejects(as_written(repaired), output_language)
    logger.info(
        "foreign_script_repair_finished",
        file=file_name,
        title=repaired.title,
        rejected=rejected,
    )
    if rejected:
        return inference.with_cost_of(repaired), RepairStatus.MIXED_AGAIN
    return repaired.with_cost_of(inference), RepairStatus.FIXED


def _rejects(repaired: InferenceResult, output_language: str) -> bool:
    """
    Say whether a repair answer is no fix: still in two scripts, or out of the asked one.

    Two scripts count even when tied, where the mixing check sees no minority to report. And an
    answer mostly in Chinese with one English word was "mixed", the repair turned that word into
    Chinese too, and an all-Chinese answer passed as fixed. So for English, any letter outside Latin
    fails it. Only English is checked: its script is certain, and it is the default.
    """
    scripts = scripts_in(repaired)
    if len(scripts) >= _MIXED:
        return True
    english = output_language.strip().casefold() in {"english", "en"}
    return english and bool(scripts) and set(scripts) != {"LATIN"}


def repair_replay(  # noqa: PLR0913 - the answer and the call and four independent settings.
    cached: InferenceResult,
    ask: Ask,
    *,
    output_language: str,
    file_name: str,
    as_written: Projection = _as_is,
    api_key: str | None = None,
    media: MediaKind = "photo",
) -> tuple[InferenceResult, RepairStatus]:
    """
    Repair an answer replayed from the cache, which a run without the setting stored mixed.

    An earlier run paid for the cached call, so a repair that answered costs only itself. One that
    did not answer (or was not needed) leaves a plain replay, at what it cost back then. Only a
    FIXED answer is worth storing in place of the cached one: the caller does that.
    """
    result, status = repair_mixed_script(
        cached.without_cost(),
        ask,
        output_language=output_language,
        file_name=file_name,
        as_written=as_written,
        api_key=api_key,
        media=media,
    )
    return (result, status) if status.answered else (cached, status)
