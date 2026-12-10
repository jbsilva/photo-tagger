"""
The photo pipeline shared by the CLI and the GUI: analyze each photo, then write what it found.

The package has these parts:

* :mod:`~photo_tagger.pipeline.types`: the options, the outcomes, and the batch totals.
* :mod:`~photo_tagger.pipeline.analysis`: :func:`analyze_photo`, one photo's prompt, model call,
  cache, language repair, and vocabulary.
* :mod:`~photo_tagger.pipeline.analyzer`: :class:`Analyzer`, a run's agents (one per worker
  thread), cache, and in-flight table, and their teardown.
* :mod:`~photo_tagger.pipeline.context`: the state a batch shares, and its per-photo records.
* :mod:`~photo_tagger.pipeline.photo`: one photo analyzed and written.
* :mod:`~photo_tagger.pipeline.passes`: one pass over the photos, serial or on a thread pool.
* :mod:`~photo_tagger.pipeline.sessions`: shoot mode, one harmonized session at a time.
* :mod:`~photo_tagger.pipeline.batch`: :func:`run_batch`, the passes, the retry pass, and the
  totals.
* :mod:`~photo_tagger.pipeline.pairs`: the RAW+JPEG pairs of a batch, analyzed once each.

The types load at once. The rest load when first used: they bring in the model SDKs,
and a command that only needs the types (``settings``, ``watch``) must start without them.
"""

import importlib
from typing import TYPE_CHECKING, Any

from photo_tagger.pipeline.types import (
    AnalysisCallbacks,
    AnalysisConfig,
    BatchTotals,
    ImageOutcome,
    PhotoAnalysis,
    ProcessingOptions,
)


if TYPE_CHECKING:
    from photo_tagger.pipeline.analysis import analyze_photo
    from photo_tagger.pipeline.analyzer import Analyzer
    from photo_tagger.pipeline.batch import run_batch


_LAZY_EXPORTS: dict[str, str] = {
    "Analyzer": "photo_tagger.pipeline.analyzer",
    "analyze_photo": "photo_tagger.pipeline.analysis",
    "run_batch": "photo_tagger.pipeline.batch",
}


def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 lazy re-export returns any symbol.
    if module_name := _LAZY_EXPORTS.get(name):
        value = getattr(importlib.import_module(module_name), name)
        globals()[name] = value
        return value
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


__all__ = [
    "AnalysisCallbacks",
    "AnalysisConfig",
    "Analyzer",
    "BatchTotals",
    "ImageOutcome",
    "PhotoAnalysis",
    "ProcessingOptions",
    "analyze_photo",
    "run_batch",
]
