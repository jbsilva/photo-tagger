"""
The analysis engine of one run: the agent, one per worker thread, the cache, and their teardown.

The CLI's batch and the GUI's generate worker both analyze photos through an :class:`Analyzer`. It
hands each worker thread an agent of its own, lets workers that meet the same pixels share one model
call, and closes every client and event loop it made when the run is over.
"""

import threading
from typing import Self
lazy from collections.abc import Callable, Mapping
lazy from pathlib import Path
lazy from types import TracebackType

lazy from pydantic_ai import Agent

from photo_tagger.ai import (
    ThreadLocalPool,
    client_of_agent,
    close_on_current_loop,
    close_thread_loop,
)
from photo_tagger.config import is_video
from photo_tagger.errors import VideoSupportError
from photo_tagger.pipeline.analysis import analyze_photo
from photo_tagger.providers import sent_api_key
lazy from photo_tagger.cache import InferenceCache
lazy from photo_tagger.metadata.exiftool_io import ExifToolLike
lazy from photo_tagger.models import GeneratedMetadata
lazy from photo_tagger.pipeline.pairs import EarlierPhotos
lazy from photo_tagger.pipeline.types import AnalysisCallbacks, AnalysisConfig, PhotoAnalysis


type PhotoAgent = Agent[None, GeneratedMetadata]


class Analyzer:
    """
    Analyze photos for one run, on as many threads as it likes, and close what it made.

    *agent* serves the thread that built the analyzer. With *agent_factory*, every other thread gets
    an agent of its own: pydantic-ai runs a call on the calling thread's event loop, and an HTTP
    connection pool shared between those loops fails with "bound to a different event loop". Without
    it every thread shares *agent*.

    With *owned*, the run made *agent* and opened *cache* for this analyzer alone, so :meth:`close`
    closes them too: the agent's client on the calling thread's loop, that loop, and the cache. The
    CLI keeps both open across the batches of a watch, so its analyzers own neither.

    *stand_ins* maps a RAW to the JPEG of its RAW+JPEG pair: the RAW is analyzed from the JPEG's
    pixels, under the JPEG's cache key, so the two files share one answer (see
    :mod:`photo_tagger.pipeline.pairs`). *earlier* is told which file each answer is cached under,
    for the next batches of a watch.

    A video needs an agent whose system prompt speaks of a video: *video_agent_factory* builds one
    per thread, on the first video, so a batch of photos builds none. Its answers go to
    *video_cache* (the run cache in the video namespace), else to *cache*. The analyzer closes the
    video agents it made, whatever *owned* says.
    """

    def __init__(  # noqa: PLR0913 - the agent and its settings plus the optional parts of a run.
        self,
        agent: PhotoAgent,
        config: AnalysisConfig,
        *,
        cache: InferenceCache | None = None,
        agent_factory: Callable[[], PhotoAgent] | None = None,
        owned: bool = False,
        stand_ins: Mapping[Path, Path] | None = None,
        earlier: EarlierPhotos | None = None,
        video_agent_factory: Callable[[], PhotoAgent] | None = None,
        video_cache: InferenceCache | None = None,
    ) -> None:
        """Analyze with *agent* and *config*, through *cache* when there is one."""
        self.agent = agent
        self.config = config
        self.cache = cache
        self.video_cache = video_cache
        self._video_factory = video_agent_factory
        # The building thread's video agent runs on that thread's loop, as *agent* does; a pool
        # would give that thread a new loop and strand *agent*'s client on the old one.
        self._video_agent: PhotoAgent | None = None
        self._video_lock = threading.Lock()
        self._video_pool = (
            ThreadLocalPool(video_agent_factory, client_of_agent)
            if video_agent_factory is not None
            else None
        )
        self.stand_ins: Mapping[Path, Path] = stand_ins or {}
        self._earlier = earlier
        self._owned = owned
        self._owner_thread = threading.get_ident()
        self._pool = (
            ThreadLocalPool(agent_factory, client_of_agent) if agent_factory is not None else None
        )
        # Content key -> the Event the first worker (the leader) sets once its result is cached.
        # Followers with the same pixels wait on it and replay the cache instead of paying a
        # duplicate model call.
        self.inflight: dict[str, threading.Event] = {}
        self.inflight_lock = threading.Lock()

    def __enter__(self) -> Self:
        """Return the analyzer, to be closed when the block ends."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close what the analyzer made, however the block ended."""
        self.close()

    def thread_agent(self) -> PhotoAgent:
        """Return the agent the calling thread must use: its own, in a worker thread."""
        if self._pool is None or threading.get_ident() == self._owner_thread:
            return self.agent
        return self._pool.get()

    def thread_video_agent(self) -> PhotoAgent:
        """
        Return the calling thread's video agent, built on first use.

        Raises :class:`~photo_tagger.errors.VideoSupportError` when this analyzer was given no way
        to build one: a frontend that does not take videos yet.
        """
        if self._video_factory is None or self._video_pool is None:
            msg = "This run cannot analyze videos"
            raise VideoSupportError(msg)
        if threading.get_ident() != self._owner_thread:
            return self._video_pool.get()
        with self._video_lock:
            if self._video_agent is None:
                self._video_agent = self._video_factory()
            return self._video_agent

    def api_key(self) -> str | None:
        """Return the API key the agent sends, so an error message can be scrubbed of it."""
        return sent_api_key(client_of_agent(self.agent))

    def analyze(
        self,
        image_path: Path,
        *,
        config: AnalysisConfig | None = None,
        et: ExifToolLike | None = None,
        callbacks: AnalysisCallbacks | None = None,
    ) -> PhotoAnalysis:
        """
        Analyze *image_path* with the calling thread's agent (see :func:`analyze_photo`).

        *config* replaces the run's settings for this photo alone: the GUI sends a photo's own hint
        this way, and a hinted photo skips the cache.
        """
        video = is_video(image_path)
        analysis = analyze_photo(
            image_path,
            self.thread_video_agent() if video else self.thread_agent(),
            config or self.config,
            et=et,
            cache=(self.video_cache or self.cache) if video else self.cache,
            inflight=(self.inflight, self.inflight_lock),
            callbacks=callbacks,
            stand_in=self.stand_ins.get(image_path),
        )
        if self._earlier is not None and analysis.answered_from is not None:
            self._earlier.add(analysis.answered_from)
        return analysis

    def close(self) -> None:
        """
        Close every worker thread's client and loop, and what the analyzer owns.

        Call it from the thread that built the analyzer, once no worker uses it any more. Closing
        twice is harmless: a run's ``finally`` and a context manager may both do it.
        """
        if self._pool is not None:
            self._pool.close()
        if self._video_pool is not None:
            self._video_pool.close()
        with self._video_lock:
            video_agent, self._video_agent = self._video_agent, None
        if video_agent is not None:
            close_on_current_loop(client_of_agent(video_agent))
        if not self._owned:
            return
        self._owned = False
        if self.cache is not None:
            self.cache.close()
        # This thread made a loop for the agent's calls; it ends with the run, so both go.
        close_on_current_loop(client_of_agent(self.agent))
        close_thread_loop()
