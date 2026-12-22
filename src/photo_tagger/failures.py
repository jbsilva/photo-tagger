"""
Why a photo failed, in words that carry no message text: a coarse bucket and an exception name.

Shared by the CLI pipeline and the GUI worker, so a failure reads the same in a run's summary, in
the window, and in telemetry. Classification goes by class name and module, so no provider SDK has
to be imported to name its errors.
"""

import httpx2
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelConnectionError,
    ModelHTTPError,
    ModelRequestTimeout,
    ModelTimeoutError,
    UnexpectedModelBehavior,
)

from photo_tagger.errors import (
    DngDecodeError,
    ImageDecodeError,
    MetadataReadError,
    VideoDecodeError,
    VideoSupportError,
)
from photo_tagger.telemetry.facts import exception_name


# The coarse failure buckets; they answer "why do photos fail" without carrying any message text.
FAILURE_TIMEOUT = "timeout"
FAILURE_CONNECTION = "connection"
FAILURE_MODEL_VALIDATION = "model-validation"
FAILURE_MODEL_API = "model-api"
FAILURE_IMAGE_READ = "image-read"
FAILURE_VIDEO_READ = "video-read"
FAILURE_METADATA_READ = "metadata-read"
FAILURE_METADATA_WRITE = "metadata-write"
FAILURE_OTHER = "other"

# The classes this package can name, most specific first: a ModelTimeoutError is also a
# ModelConnectionError, and both are ModelAPIErrors. pydantic-ai raises its HTTP errors as private
# subclasses named by category (ModelAuthenticationError, ModelServerError), whose names hold none
# of the words the name rules below look for, so every real provider error used to land in "other".
_BUCKETS: tuple[tuple[tuple[type[BaseException], ...], str], ...] = (
    # ModelRequestTimeout (the request timeout) is a plain ModelAPIError, so it is named here.
    (
        (ModelTimeoutError, ModelRequestTimeout, TimeoutError, httpx2.TimeoutException),
        FAILURE_TIMEOUT,
    ),
    ((ModelConnectionError, ConnectionError, httpx2.TransportError), FAILURE_CONNECTION),
    ((UnexpectedModelBehavior,), FAILURE_MODEL_VALIDATION),
    ((ModelAPIError,), FAILURE_MODEL_API),
    ((DngDecodeError, ImageDecodeError), FAILURE_IMAGE_READ),
    ((VideoDecodeError,), FAILURE_VIDEO_READ),
    ((MetadataReadError,), FAILURE_METADATA_READ),
)


def classify_failure(exc: BaseException) -> str:
    """
    Map an exception from one photo's processing to a coarse failure bucket.

    The known classes go first, by isinstance. The name rules after them cover SDKs that are not
    imported here (a rawpy or PIL error, another HTTP client).
    """
    for classes, bucket in _BUCKETS:
        if isinstance(exc, classes):
            return bucket
    module = type(exc).__module__ or ""
    if module.startswith(("rawpy", "PIL")):
        return FAILURE_IMAGE_READ
    if module.startswith("av"):
        return FAILURE_VIDEO_READ
    name = type(exc).__name__
    for words, bucket in _NAME_RULES:
        if any(word in name for word in words):
            return bucket
    return FAILURE_OTHER


# Words in the class names of SDKs not imported here, in order: the first match names the bucket.
_NAME_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("Timeout",), FAILURE_TIMEOUT),
    (("Connect", "Network", "Pool"), FAILURE_CONNECTION),
    (("Validation",), FAILURE_MODEL_VALIDATION),
    (("Image",), FAILURE_IMAGE_READ),
    (("Status", "HTTP", "API"), FAILURE_MODEL_API),
)


def failure_type(exc: BaseException) -> str:
    """
    Name the exception behind a failed photo, with the HTTP status if it has one.

    ``ModelHTTPError(404)`` tells a missing model from a rejected key, where the bucket only says
    "model-api". A class name and a status code are facts about the code and the server, never text
    from the photo or the server's reply. A class from the user's own code is ``?``, as in a crash
    report: its name is theirs.
    """
    name = exception_name(type(exc))
    status = _status_code(exc)
    return f"{name}({status})" if status is not None else name


def _status_code(exc: BaseException) -> int | None:
    """Return the HTTP status an SDK exception carries, on itself or on its response."""
    for holder in (exc, _attribute(exc, "response")):
        status = _attribute(holder, "status_code")
        if isinstance(status, int) and not isinstance(status, bool):
            return status
    return None


def _attribute(value: object, name: str) -> object:
    """Read an attribute that an SDK may implement as a property that raises."""
    try:
        return getattr(value, name, None)
    except Exception:  # noqa: BLE001 - an SDK property may raise anything; there is no status then.
        return None


# HTTP status codes that retrying cannot fix: the request itself is rejected, not the server
# having a bad moment (contrast 408, 429, and 5xx, which a pause and a second attempt can clear).
# A wrong credential (401, 403) and a request refused as malformed (422) come back the same on the
# retry pass. 400 and 404 stay retryable: LM Studio answers them while a model loads or after an
# idle unload, and the pause before the retry pass is often what that needs.
_NON_RETRYABLE_STATUS_CODES = frozenset({401, 403, 422})


# Local failures a second attempt meets again: the file is not an image the decoders read, this
# install cannot read videos, or the file is gone or may not be opened. A NAS that drops for a
# moment is a ConnectionError or a MetadataReadError, and those stay retryable.
_PERMANENT_LOCAL = (
    DngDecodeError,
    ImageDecodeError,
    VideoDecodeError,
    VideoSupportError,
    FileNotFoundError,
    PermissionError,
)
# Pillow's errors, by name so this module does not import Pillow: a file it cannot identify, and
# one over its pixel limit.
_PERMANENT_PILLOW = frozenset({"UnidentifiedImageError", "DecompressionBombError"})


def is_out_of_reach(exc: BaseException) -> bool:
    """
    Report whether *exc* says the file is missing or locked: hopeless now, but not for good.

    The retry pass seconds later meets the same, so it counts as permanent there. A watch waits
    minutes and hours, in which a shared folder comes back or another program lets go of the file.
    """
    return isinstance(exc, (FileNotFoundError, PermissionError))


def is_permanent_failure(exc: BaseException) -> bool:
    """Report whether *exc* is one no retry pass could ever recover from."""
    if isinstance(exc, _PERMANENT_LOCAL) or type(exc).__name__ in _PERMANENT_PILLOW:
        return True
    status = exc.status_code if isinstance(exc, ModelHTTPError) else _status_code(exc)
    return status in _NON_RETRYABLE_STATUS_CODES
