"""Tests for the provider registry: shared HTTP plumbing, parsers, and backends."""

import json
import typing
from http import HTTPStatus
from typing import Any

import httpx2
import pytest

from photo_tagger import providers
from photo_tagger.errors import ProviderError
from photo_tagger.providers import PROVIDER_NAMES, ProviderName, get_backend


class _DummyResponse:
    """Minimal httpx2-style response stub for listing tests."""

    def __init__(self, status_code: int, payload: Any) -> None:  # noqa: ANN401
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:  # noqa: ANN401
        return self._payload

    @property
    def text(self) -> str:
        return json.dumps(self._payload)


def _patch_httpx2_get(
    monkeypatch: pytest.MonkeyPatch,
    response: _DummyResponse,
) -> list[dict[str, Any]]:
    """Record every httpx2.get call and return *response* for each."""
    calls: list[dict[str, Any]] = []

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> _DummyResponse:
        calls.append({"url": url, "headers": headers, "timeout": timeout})
        return response

    monkeypatch.setattr(httpx2, "get", fake_get)
    return calls


# ---------------------------------------------------------------------------
# Registry invariants
# ---------------------------------------------------------------------------


def test_provider_names_match_the_literal() -> None:
    """The runtime registry stays in lockstep with the ProviderName Literal."""
    assert set(PROVIDER_NAMES) == set(typing.get_args(ProviderName))


def test_get_backend_returns_each_registered_backend() -> None:
    """Every advertised name resolves to a backend that reports the same name."""
    for name in PROVIDER_NAMES:
        assert get_backend(name).name == name


def test_get_backend_rejects_unknown_name() -> None:
    """An unknown provider name raises ProviderError rather than KeyError."""
    with pytest.raises(ProviderError):
        get_backend("does-not-exist")


def test_openai_backend_requires_api_key_but_local_ones_do_not() -> None:
    """Only the hosted OpenAI backend flags itself as needing a key."""
    assert get_backend("openai").requires_api_key is True
    assert get_backend("ollama").requires_api_key is False
    assert get_backend("lmstudio").requires_api_key is False
    assert get_backend("llamacpp").requires_api_key is False


def test_llamacpp_backend_is_openai_compatible() -> None:
    """The llama.cpp backend speaks the OpenAI API on llama-server's default port."""
    backend = get_backend("llamacpp")
    assert backend.default_base_url.endswith(":8080/v1")
    listing = backend.build_listing_url("http://localhost:8080/v1")
    assert listing == "http://localhost:8080/v1/models"


# ---------------------------------------------------------------------------
# Shared HTTP plumbing
# ---------------------------------------------------------------------------


def test_validate_listing_url_rejects_missing_scheme() -> None:
    """A non-http(s) scheme is caught up-front before httpx2 is invoked."""
    with pytest.raises(ProviderError):
        providers._validate_listing_url("ftp:///models", event_prefix="x")  # noqa: SLF001


def test_validate_listing_url_rejects_missing_host() -> None:
    """A URL with no netloc never reaches the network."""
    with pytest.raises(ProviderError):
        providers._validate_listing_url("http:///models", event_prefix="x")  # noqa: SLF001


def test_truncate_for_log_caps_long_bodies() -> None:
    """A response body well past the cap is shortened with an overflow marker."""
    body = "x" * 5_000
    out = providers._truncate_for_log(body)  # noqa: SLF001
    assert len(out) < len(body)
    assert out.startswith("x" * 100)
    assert "more chars" in out


def test_truncate_for_log_passes_short_bodies_through() -> None:
    """Short bodies are returned unchanged so the log stays useful for tiny errors."""
    assert providers._truncate_for_log("model not found") == "model not found"  # noqa: SLF001


def test_fetch_listing_handles_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A connection error is wrapped in ProviderError."""

    def boom(url: str, *, headers: dict[str, str], timeout: float) -> Any:  # noqa: ANN401
        msg = "nope"
        raise httpx2.ConnectError(msg)

    monkeypatch.setattr(httpx2, "get", boom)
    with pytest.raises(ProviderError):
        providers._fetch_listing("http://host/models", None, event_prefix="x")  # noqa: SLF001


def test_fetch_listing_handles_non_ok_response(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-OK status code is fatal."""
    _patch_httpx2_get(monkeypatch, _DummyResponse(HTTPStatus.SERVICE_UNAVAILABLE, {}))
    with pytest.raises(ProviderError):
        providers._fetch_listing("http://host/models", None, event_prefix="x")  # noqa: SLF001


def test_fetch_listing_handles_invalid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 200 response with malformed JSON is also fatal."""

    class Broken(_DummyResponse):
        def json(self) -> Any:  # noqa: ANN401
            msg = "not json"
            raise ValueError(msg)

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> Broken:
        return Broken(HTTPStatus.OK, "not json")

    monkeypatch.setattr(httpx2, "get", fake_get)
    with pytest.raises(ProviderError):
        providers._fetch_listing("http://host/models", None, event_prefix="x")  # noqa: SLF001


def test_fetch_listing_sends_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """When an api_key is given it travels as an Authorization header."""
    calls = _patch_httpx2_get(monkeypatch, _DummyResponse(HTTPStatus.OK, {"data": []}))
    providers._fetch_listing("http://host/models", "secret", event_prefix="x")  # noqa: SLF001
    assert calls[0]["headers"]["Authorization"] == "Bearer secret"


@pytest.mark.parametrize("key", ["sk-secret\r\n", " sk-secret ", "sk-secret"])
def test_the_space_around_an_api_key_is_dropped(key: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A .env file with Windows line endings left a line break in the key."""
    monkeypatch.setenv("OPENAI_API_KEY", key)
    backend = get_backend("openai")
    assert backend.resolve_api_key(None) == "sk-secret"
    assert backend.resolve_api_key("  ") == "sk-secret"
    assert backend.resolve_api_key(key) == "sk-secret"


@pytest.mark.parametrize("key", ["\u201csk-secret\u201d", "sk-\r\nsecret", "sk-secret\x00"])
def test_a_key_no_header_can_hold_is_refused_without_quoting_it(key: str) -> None:
    """A curly quote ended in a traceback, and a line break in an error that showed the key."""
    with pytest.raises(ProviderError, match="API key has a character") as caught:
        get_backend("openai").list_models("http://127.0.0.1:9/v1", key)
    assert "secret" not in str(caught.value)


def test_redact_secret_replaces_every_occurrence() -> None:
    """The api key is never left recoverable in a string headed for a log."""
    text = "echo: Authorization: Bearer sk-super-secret"
    assert "sk-super-secret" not in providers._redact_secret(text, "sk-super-secret")  # noqa: SLF001


def test_redact_secret_passes_through_when_no_key() -> None:
    """With no api key configured there is nothing to redact."""
    assert providers._redact_secret("plain text", None) == "plain text"  # noqa: SLF001


def test_fetch_listing_redacts_api_key_from_error_body(monkeypatch: pytest.MonkeyPatch) -> None:
    """A server that echoes the Authorization header back must not leak it via ProviderError."""

    class Echo(_DummyResponse):
        @property
        def text(self) -> str:
            return "Bad request. Authorization: Bearer sk-super-secret"

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> Echo:
        return Echo(HTTPStatus.BAD_REQUEST, {})

    monkeypatch.setattr(httpx2, "get", fake_get)
    with pytest.raises(ProviderError) as exc_info:
        providers._fetch_listing(  # noqa: SLF001
            "http://host/models",
            "sk-super-secret",
            event_prefix="x",
        )
    assert "sk-super-secret" not in str(exc_info.value)


def test_fetch_listing_redacts_a_url_echoed_in_an_error_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A gateway that quotes the request URL must not leak its password or its query key."""

    class Echo(_DummyResponse):
        @property
        def text(self) -> str:
            return "No route for GET http://user:pw@gateway/v1/models?api-key=sk-query-key"

    monkeypatch.setattr(httpx2, "get", lambda *_a, **_kw: Echo(HTTPStatus.NOT_FOUND, {}))
    with pytest.raises(ProviderError) as exc_info:
        providers._fetch_listing(  # noqa: SLF001
            "http://user:pw@gateway/v1/models?api-key=sk-query-key",
            None,
            event_prefix="x",
        )
    message = str(exc_info.value)
    assert "pw@" not in message
    assert "sk-query-key" not in message


def test_fetch_listing_redacts_a_url_the_client_rewrote(monkeypatch: pytest.MonkeyPatch) -> None:
    """Httpx2 drops a default port, so the URL in its error no longer matches the one we sent."""

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> None:
        msg = "boom at http://user:pw@host/v1/models?api-key=sk-listing-key"
        raise httpx2.ConnectError(msg)

    monkeypatch.setattr(httpx2, "get", fake_get)
    with pytest.raises(ProviderError) as exc_info:
        providers._fetch_listing(  # noqa: SLF001
            "http://user:pw@host:80/v1/models?api-key=sk-listing-key",
            None,
            event_prefix="x",
        )
    assert "sk-listing-key" not in str(exc_info.value)
    assert "pw@" not in str(exc_info.value)


# ---------------------------------------------------------------------------
# Listing parsers
# ---------------------------------------------------------------------------


def test_openai_model_ids_returns_ids() -> None:
    """A well-formed OpenAI-style listing yields just the id strings."""
    listing = {"data": [{"id": "alpha"}, {"id": "beta"}, {"name": "no-id"}]}
    assert providers._openai_model_ids(listing) == ["alpha", "beta"]  # noqa: SLF001


def test_openai_model_ids_handles_non_list_data() -> None:
    """A listing whose 'data' field is not a list yields no models."""
    assert providers._openai_model_ids({"data": {"bad": "shape"}}) == []  # noqa: SLF001


def test_ollama_model_names_returns_names() -> None:
    """Ollama's /api/tags returns a 'models' array of objects with a 'name'."""
    listing = {"models": [{"name": "llava:34b"}, {"name": "qwen-vl"}, {"size": 1234}]}
    assert providers._ollama_model_names(listing) == ["llava:34b", "qwen-vl"]  # noqa: SLF001


def test_ollama_model_names_handles_non_list_models() -> None:
    """A listing whose 'models' field is not a list yields no models."""
    assert providers._ollama_model_names({"models": "not-a-list"}) == []  # noqa: SLF001


# ---------------------------------------------------------------------------
# Backend behavior (URL building + validation)
# ---------------------------------------------------------------------------


def test_lmstudio_backend_lists_models_from_v1_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """The LM Studio backend queries <base>/models and parses the OpenAI shape."""
    calls = _patch_httpx2_get(monkeypatch, _DummyResponse(HTTPStatus.OK, {"data": [{"id": "m"}]}))
    models = get_backend("lmstudio").list_models("http://localhost:1234/v1", None)
    assert models == ["m"]
    assert calls[0]["url"].endswith("/models")
    assert calls[0]["timeout"] == pytest.approx(5.0)


def test_ollama_backend_strips_v1_suffix(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Ollama backend rewrites a /v1 base URL to /api/tags before listing."""
    calls = _patch_httpx2_get(
        monkeypatch,
        _DummyResponse(HTTPStatus.OK, {"models": [{"name": "vision-pro"}]}),
    )
    get_backend("ollama").validate_model("http://localhost:11434/v1", "vision-pro", None)
    assert calls[0]["url"] == "http://localhost:11434/api/tags"


def test_validate_model_raises_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """ProviderError is raised when the requested model id is not in the listing."""
    _patch_httpx2_get(monkeypatch, _DummyResponse(HTTPStatus.OK, {"data": [{"id": "other"}]}))
    backend = get_backend("lmstudio")

    # Only the call under test runs inside the block, so the error can come from nowhere else.
    with pytest.raises(ProviderError):
        backend.validate_model("http://localhost:1234/v1", "missing", None)


def test_build_provider_returns_a_provider() -> None:
    """Each backend can construct its concrete pydantic-ai provider object."""
    for name in PROVIDER_NAMES:
        provider = get_backend(name).build_provider("http://localhost/v1", "key")
        assert provider is not None


def test_redact_url_strips_credentials_and_preserves_host_and_port() -> None:
    """Embedded user credentials are replaced with *** even on malformed or out-of-range ports."""
    assert providers.redact_url("https://user:secret@gpu.example.com:8443/v1") == (
        "https://***@gpu.example.com:8443/v1"
    )
    assert providers.redact_url("http://localhost:1234/v1") == "http://localhost:1234/v1"
    assert (
        providers.redact_url("https://user:secret@host:badport/v1") == "https://***@host:badport/v1"
    )
    assert providers.redact_url("https://user:secret@host:99999/v1") == "https://***@host:99999/v1"


def test_fetch_listing_rejects_non_object_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """A JSON list or null from a misconfigured endpoint raises ProviderError cleanly."""
    _patch_httpx2_get(monkeypatch, _DummyResponse(HTTPStatus.OK, ["not", "an", "object"]))
    backend = get_backend("lmstudio")
    with pytest.raises(ProviderError, match="Expected JSON object"):
        backend.list_models("http://localhost:1234/v1", None)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://u:p@[::1/v1", "http://***@[::1/v1"),
        (
            "https://gw.example/v1?api-key=SECRET&mode=x",
            "https://gw.example/v1?api-key=***&mode=***",
        ),
        ("https://gw.example/v1?flag&empty=", "https://gw.example/v1?flag&empty="),
        ("https://a:b@host/p?key=1#part", "https://***@host/p?key=***#***"),
        ("https://host/a//b@c", "https://host/a//b@c"),
        ("not a url", "not a url"),
    ],
)
def test_redact_url_never_raises_and_hides_query_values(url: str, expected: str) -> None:
    """Malformed hosts do not raise, and every query value is hidden while its key stays."""
    assert providers.redact_url(url) == expected


@pytest.mark.parametrize("name", ["lmstudio", "llamacpp", "ollama"])
def test_a_local_provider_never_sends_the_openai_key(
    name: ProviderName,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    With no key of its own, the OpenAI SDK would read OPENAI_API_KEY by itself.

    That sent a real OpenAI key as a Bearer token to the LM Studio or llama.cpp URL.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    backend = get_backend(name)
    provider = backend.make_provider("http://example.invalid/v1", backend.resolve_api_key(None))
    assert provider.client.api_key != "sk-secret"


def test_listing_urls_keep_a_gateway_s_query_string() -> None:
    """A key in the query used to be dropped, or the path was put after it."""
    from photo_tagger.providers import _ollama_listing_url, _openai_listing_url  # noqa: PLC0415

    url = "https://gw.example.com/v1?api-key=abc"
    assert _openai_listing_url(url) == "https://gw.example.com/v1/models?api-key=abc"
    assert _ollama_listing_url(url) == "https://gw.example.com/api/tags?api-key=abc"


@pytest.mark.parametrize("url", ["http://[::1/v1", "http://localhost:badport/v1"])
def test_a_malformed_url_is_a_provider_error_not_a_traceback(url: str) -> None:
    """Both used to escape as ValueError or httpx2.InvalidURL and crash the CLI."""
    backend = get_backend("lmstudio")
    with pytest.raises(ProviderError):
        backend.list_models(url, None)


def test_ollama_takes_a_model_name_without_its_tag(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ollama lists llava:latest and serves it as llava, so --model llava must pass the check."""
    monkeypatch.setattr(
        "photo_tagger.providers.httpx2.get",
        lambda *_a, **_k: _DummyResponse(200, {"models": [{"name": "llava:latest"}]}),
    )
    backend = get_backend("ollama")
    backend.validate_model("http://localhost:11434/v1", "llava", None)
    with pytest.raises(ProviderError):
        backend.validate_model("http://localhost:11434/v1", "qwen", None)


@pytest.mark.parametrize(("status", "passes"), [(404, True), (403, False)])
def test_a_custom_openai_gateway_without_a_model_list_is_let_through(
    monkeypatch: pytest.MonkeyPatch,
    status: int,
    *,
    passes: bool,
) -> None:
    """Many gateways serve chat only; a 404 on /models says nothing, a 403 is a real problem."""
    monkeypatch.setattr(
        "photo_tagger.providers.httpx2.get",
        lambda *_a, **_k: _DummyResponse(status, {"error": "no"}),
    )
    check = lambda: get_backend("openai").validate_model("https://gw.example.com/v1", "m", "k")  # noqa: E731
    if passes:
        check()
    else:
        with pytest.raises(ProviderError):
            check()


def test_redact_urls_in_hides_a_key_inside_an_error_message() -> None:
    """An SDK error that quotes the URL must not carry the key into a report."""
    text = "Error calling https://user:pw@gw.example/v1?api-key=secret: timed out"
    assert providers.redact_urls_in(text) == (
        "Error calling https://***@gw.example/v1?api-key=***: timed out"
    )
    assert providers.redact_urls_in("no URL here") == "no URL here"
    assert providers.redact_urls_in("[https://gw/v1?key=secret]") == "[https://gw/v1?key=***]"
    in_query = providers.redact_urls_in("GET http://gw/v1?key=sk-q failed", api_key="sk-q")
    assert in_query == "GET http://gw/v1?key=*** failed"  # the URL first, so no stray "]"
    echoed = "401: Authorization: Bearer sk-echoed"
    assert providers.redact_urls_in(echoed, api_key="sk-echoed") == (
        "401: Authorization: Bearer [REDACTED]"
    )


def _gateway_error(page: str) -> RuntimeError:
    """Build an SDK error with *page* in its text, around a transport error that has it too."""
    error = RuntimeError(f"status_code: 502, body: {page}")
    error.__cause__ = ValueError(page)
    return error


def test_a_gateway_s_error_page_is_cut_short_in_the_text_and_the_traceback() -> None:
    """A page of 200 KB went whole into the console, the log, the CSV, and the JSON."""
    page = "<p>Bad gateway</p>\n" * 5000

    error = _gateway_error(page)

    text = providers.error_text(error)
    assert text.startswith("status_code: 502, body: <p>Bad gateway</p>")
    assert "more chars]" in text
    trace = providers.scrubbed_traceback(error)
    assert "ValueError: <p>Bad gateway</p>" in trace
    assert "RuntimeError: status_code: 502" in trace
    assert len(text) < 1000 < len(page) > len(trace)  # noqa: PLR2004 - 1 KB fits a CSV cell
    assert len(trace) < 5000  # noqa: PLR2004 - a few KB fit a log entry


@pytest.mark.parametrize("before", [465, 485])
def test_a_key_at_the_cut_leaves_no_part_of_itself(before: int) -> None:
    """
    Cut first, half a key would no longer look like the key to hide.

    The cut falls into the key of the error's own text, and then into the one of its cause.
    """
    key = "sk-0123456789abcdef"
    error = _gateway_error("." * before + key + "." * 2000)

    for text in (
        providers.error_text(error, api_key=key),
        providers.scrubbed_traceback(error, api_key=key),
    ):
        assert "sk-0" not in text


def test_a_short_error_keeps_its_whole_text() -> None:
    """Only a long one is cut."""
    error = _gateway_error("model not found")

    assert providers.error_text(error) == "status_code: 502, body: model not found"
    assert "ValueError: model not found\n" in providers.scrubbed_traceback(error)
