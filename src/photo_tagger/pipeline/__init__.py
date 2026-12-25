"""
The photo pipeline shared by the CLI and the GUI: analyze each photo, then write what it found.

The package has these parts:

* :mod:`~photo_tagger.pipeline.types`: the options, the outcomes, and the batch totals.
* :mod:`~photo_tagger.pipeline.pixels`: what the model sees of a photo or a video, and the cache
  key of it.
* :mod:`~photo_tagger.pipeline.answers`: one photo's answer, from the cache or the model, with the
  language repair and the vocabulary.
* :mod:`~photo_tagger.pipeline.analysis`: :func:`analyze_photo`, one photo's metadata read, prompt,
  and answer.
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

from photo_tagger.pipeline.types import (
    AnalysisCallbacks,
    AnalysisConfig,
    BatchTotals,
    ImageOutcome,
    PhotoAnalysis,
    ProcessingOptions,
)
lazy from photo_tagger.pipeline.analysis import analyze_photo
lazy from photo_tagger.pipeline.analyzer import Analyzer
lazy from photo_tagger.pipeline.batch import run_batch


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
