"""Tests for how a failed photo is named: a coarse bucket, an exception name, and permanence."""

from typing import cast

import httpx2
import pytest
from pydantic_ai.exceptions import (
    ModelHTTPError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelRequestTimeout,
    ModelServerError,
    ModelUnavailableError,
    UnexpectedModelBehavior,
)

from photo_tagger.errors import DngDecodeError, MetadataReadError, VideoSupportError
from photo_tagger.failures import classify_failure, failure_type, is_permanent_failure


def _exception_like(name: str, module: str = "builtins") -> BaseException:
    """Build an exception instance whose class name/module mirror a real SDK's."""
    cls = cast("type[Exception]", type(name, (Exception,), {"__module__": module}))
    return cls()


@pytest.mark.parametrize(
    ("exc", "bucket"),
    [
        (TimeoutError(), "timeout"),
        (ModelRequestTimeout("m", 60.0), "timeout"),
        (_exception_like("ReadTimeout", "httpx2"), "timeout"),
        (_exception_like("ConnectError", "httpx2"), "connection"),
        (UnexpectedModelBehavior("bad answer"), "model-validation"),
        (_exception_like("ValidationError", "pydantic"), "model-validation"),
        (_exception_like("HTTPStatusError", "httpx2"), "model-api"),
        (_exception_like("LibRawFileUnsupportedError", "rawpy._rawpy"), "image-read"),
        (_exception_like("UnidentifiedImageError", "PIL"), "image-read"),
        (RuntimeError("anything"), "other"),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_classify_failure_buckets_common_exceptions(exc: BaseException, bucket: str) -> None:
    """Exception classes map to the coarse buckets by name/module, never by message."""
    assert classify_failure(exc) == bucket


class _Response:
    status_code = 503


class _BrokenResponseError(Exception):
    @property
    def response(self) -> object:
        msg = "no response yet"
        raise RuntimeError(msg)


def test_failure_type_adds_the_http_status_when_there_is_one() -> None:
    """The status comes from the exception or its response; an odd SDK property is survived."""
    assert failure_type(ModelHTTPError(status_code=404, model_name="m")) == "ModelHTTPError(404)"
    on_response = _exception_like("HTTPStatusError", "httpx2")
    on_response.response = _Response()  # type: ignore[attr-defined, ty:missing-attribute]
    assert failure_type(on_response) == "HTTPStatusError(503)"
    # Defined here, outside any library: a class of the user's own code, named "?".
    assert failure_type(_BrokenResponseError()) == "?"
    flagged = _exception_like("Weird")
    flagged.status_code = True  # type: ignore[attr-defined, ty:missing-attribute]
    assert failure_type(flagged) == "Weird"


def test_only_a_rejected_request_or_a_bomb_is_permanent() -> None:
    """Permanent 4xx rejections and decompression bombs do not become right by waiting."""
    from PIL import Image  # noqa: PLC0415

    for status in (401, 403, 422):
        assert is_permanent_failure(ModelHTTPError(status_code=status, model_name="m"))
    assert is_permanent_failure(Image.DecompressionBombError("too many pixels"))
    # A local server answers 400 or 404 while a model loads; the pause can clear it.
    for status in (400, 404, 429):
        assert not is_permanent_failure(ModelHTTPError(status_code=status, model_name="m"))
    assert not is_permanent_failure(ModelHTTPError(status_code=503, model_name="m"))
    assert not is_permanent_failure(TimeoutError())


@pytest.mark.parametrize(
    ("category", "status"),
    [
        (ModelRequestRejectedError, 401),
        (ModelRateLimitError, 429),
        (ModelServerError, 500),
        (ModelUnavailableError, 503),
    ],
    ids=lambda value: value if isinstance(value, int) else value.__name__,
)
def test_a_real_provider_http_error_lands_in_model_api(
    category: type[ModelRateLimitError],
    status: int,
) -> None:
    """
    Pydantic-ai raises its HTTP errors as subclasses named by category.

    ModelAuthenticationError and its kind hold none of the words the name rules look for, so every
    real provider error landed in "other". The tests used to pass on hand-made classes.
    """
    exc = ModelHTTPError.for_category(category, status_code=status, model_name="m")
    assert classify_failure(exc) == "model-api"


@pytest.mark.parametrize(
    ("exc", "bucket"),
    [
        (httpx2.ReadError("reset"), "connection"),
        (httpx2.RemoteProtocolError("closed"), "connection"),
        (DngDecodeError("bad"), "image-read"),
        (MetadataReadError("unreadable"), "metadata-read"),
    ],
    ids=lambda value: value if isinstance(value, str) else type(value).__name__,
)
def test_known_classes_land_in_their_bucket(exc: BaseException, bucket: str) -> None:
    """These used to land in "other": their names matched no rule."""
    assert classify_failure(exc) == bucket


@pytest.mark.parametrize(
    "exc",
    [DngDecodeError("bad"), FileNotFoundError("gone"), PermissionError("denied")],
    ids=lambda value: type(value).__name__,
)
def test_local_failures_a_retry_cannot_fix_are_permanent(exc: BaseException) -> None:
    """A retry pass would meet the same file and the same error."""
    assert is_permanent_failure(exc)


def test_a_rejected_key_is_permanent_whatever_class_carries_it() -> None:
    """The categorized 401 is a ModelHTTPError subclass; its status decides."""
    rejected = ModelHTTPError.for_category(
        ModelRequestRejectedError,
        status_code=401,
        model_name="m",
    )
    assert is_permanent_failure(rejected)
    assert not is_permanent_failure(MetadataReadError("NAS dropped"))


def test_a_raw_only_its_preview_could_be_read_of_is_a_lasting_image_failure() -> None:
    """A retry decodes the same file the same way, so it is not worth a pass."""
    from photo_tagger.errors import ImageDecodeError  # noqa: PLC0415

    exc = ImageDecodeError("IMG.NEF: its 160x120 preview is too small to describe")
    assert classify_failure(exc) == "image-read"
    assert is_permanent_failure(exc)


def test_a_video_this_install_cannot_read_is_not_retried() -> None:
    """PyAV does not appear between the first pass and the retry pass."""
    assert is_permanent_failure(VideoSupportError("no PyAV"))
