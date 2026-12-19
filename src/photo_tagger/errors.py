"""
Domain exceptions raised by library modules.

These replace ``SystemExit`` in non-CLI code so that callers (tests, future library consumers) can
handle failures without catching ``SystemExit``. The CLI commands translate them into exit codes at
their boundary.
"""

from typing import Protocol


class BatchOutcome(Protocol):
    """
    What a batch error reports of its totals; ``pipeline.types.BatchTotals`` is the real one.

    A protocol, not that class: the errors are imported by the pure modules, which must not pull in
    the pipeline (and through it ExifTool), even for an annotation.
    """

    @property
    def total_files(self) -> int:
        """How many photos the batch was given."""
        ...

    @property
    def failed_files(self) -> list[str]:
        """The photos that failed."""
        ...

    @property
    def interrupted(self) -> bool:
        """Whether a Ctrl-C or a stop ended the batch early."""
        ...


class PhotoTaggerError(Exception):
    """Base for all photo-tagger domain errors."""


class ProviderError(PhotoTaggerError):
    """A provider validation or connectivity check failed."""

    def __init__(self, message: str, *, status: int | None = None) -> None:
        """Keep the HTTP status of the failed request, when there was one."""
        super().__init__(message)
        self.status = status


class DiscoveryError(PhotoTaggerError):
    """File discovery or skip-list loading failed."""


class BatchError(PhotoTaggerError):
    """One or more photos in a batch failed to process."""

    totals: BatchOutcome | None

    def __init__(self, totals: BatchOutcome | None = None) -> None:
        """Attach the batch *totals* as a typed attribute while keeping ``args`` compatible."""
        self.totals = totals
        super().__init__(totals)

    def __str__(self) -> str:
        """
        Say how the batch ended in one line.

        The default was the repr of the whole totals, every file path included, in each log line.
        """
        totals = self.totals
        if totals is None:
            return "the batch did not finish"
        failed, total = len(totals.failed_files), totals.total_files
        if totals.interrupted:
            return f"interrupted with {total - failed} of {total} photo(s) done"
        return f"{failed} of {total} photo(s) failed"


class PromptFileError(PhotoTaggerError):
    """The configured prompt file cannot be read, or holds nothing to send."""


class ObservabilityError(PhotoTaggerError):
    """``--otel`` was asked for but tracing cannot be set up (no endpoint, or no OTel SDK)."""


class MetadataReadError(PhotoTaggerError):
    """ExifTool could not read the metadata a photo already carries, so nothing may be written."""


class FieldError(PhotoTaggerError):
    """A copyright template or a ``--set TAG=VALUE`` assignment cannot be used as written."""


class ConfigFileError(PhotoTaggerError):
    """
    The config file on disk cannot be updated in place.

    Reading a config is always best-effort (a broken file is logged and ignored, see
    :func:`photo_tagger.config_file.load_config`), but *writing* one back is not: the GUI's Save
    Settings has to preserve everything it does not manage, and it cannot do that with a file it
    could not parse. Raised so the window reports the problem and leaves the file alone.
    """


class DngDecodeError(PhotoTaggerError):
    """The Deflate DNG fallback cannot decode a file: another kind of DNG, or a damaged one."""


class ImageDecodeError(PhotoTaggerError):
    """A photo cannot be decoded into an image worth sending to the model."""


class VideoSupportError(PhotoTaggerError):
    """A batch holds a video, but PyAV (the ``video`` extra) is missing or will not load."""


class VideoDecodeError(PhotoTaggerError):
    """A video cannot be read: not a video, no video stream, or cut short (a half-copied file)."""
