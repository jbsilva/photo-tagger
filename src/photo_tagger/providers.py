"""
Vision-language backend registry.

Each backend answers three questions: where do I list available models, how do I read model ids out
of that listing, and how do I build the pydantic-ai provider object? Bundling those (and the name
users see) as a :class:`ProviderBackend` (the Strategy pattern) means adding a backend is one entry
in ``_BACKENDS``, and its defaults and its name in the ``ProviderName`` Literal in
:mod:`photo_tagger.config` (a test keeps the two in step), with no edits scattered across the agent
setup, the CLI ``--provider`` choices, or the model-validation paths.

The shared HTTP plumbing (URL validation, listing fetch, body truncation for logs) lives here once;
every backend reuses it instead of re-implementing it.
"""

import re
import traceback
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from http import HTTPStatus

import httpx2
from loguru import logger
lazy from openai import AsyncOpenAI
lazy from pydantic_ai.providers.ollama import OllamaProvider
lazy from pydantic_ai.providers.openai import OpenAIProvider

from photo_tagger.config import (
    BUILTIN_LLAMACPP_BASE_URL,
    BUILTIN_LMSTUDIO_BASE_URL,
    BUILTIN_OLLAMA_BASE_URL,
    BUILTIN_OPENAI_BASE_URL,
    ProviderName,
    provider_env_api_key,
    provider_env_base_url,
)
from photo_tagger.errors import ProviderError


# Public API. Listing these here also marks the module-level constants as
# deliberately public, so CodeQL does not flag them as unused globals.
__all__ = [
    "PROVIDER_LABELS",
    "PROVIDER_NAMES",
    "ChatProvider",
    "ProviderBackend",
    "ProviderName",
    "error_text",
    "get_backend",
    "redact_url",
    "redact_urls_in",
    "scrubbed_traceback",
    "sent_api_key",
]

# A pydantic-ai provider this package knows how to construct. A lazy alias: the SDKs load only when
# a provider is built, so commands that never talk to a model start without them.
type ChatProvider = OllamaProvider | OpenAIProvider

# Cap on the response body included in failure logs. A misconfigured provider can
# return an entire HTML page (or echo back the request including an Authorization
# header); we do not want a multi-MB string, or a secret, in the log file.
_MAX_LOGGED_BODY_CHARS = 500
_LISTING_TIMEOUT_SECONDS = 5.0


def _truncate_for_log(text: str, *, limit: int = _MAX_LOGGED_BODY_CHARS) -> str:
    """Return *text* trimmed to *limit* chars with a tail marker on overflow."""
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [{len(text) - limit} more chars]"


# The user info of a URL: everything between "//" and the last "@" before the path. Matched as
# text rather than parsed, because urlsplit raises on some malformed hosts ("[::1" with no "]").
_URL_USER_INFO = re.compile(r"^([^/?#]*//)[^/?#]*@")


def _redact_query_value(pair: str) -> str:
    """Hide the value of one ``key=value`` pair, keeping the key so the log says what it was."""
    key, equals, value = pair.partition("=")
    return f"{key}=***" if equals and value else pair


def redact_url(url: str) -> str:
    """
    Strip embedded user credentials and query values from *url* before logging or displaying it.

    Gateways often take the key in the query (``?api-key=...``), so every query value is hidden, not
    only the ones that look secret. A fragment can carry a token too (an OAuth implicit grant does),
    so it is hidden whole. Never raises: a URL too broken to parse is exactly the one that ends up
    in an error message.
    """
    head, hash_mark, fragment = url.partition("#")
    base, question_mark, query = head.partition("?")
    base = _URL_USER_INFO.sub(r"\1***@", base, count=1)
    if query:
        query = "&".join(_redact_query_value(pair) for pair in query.split("&"))
    if fragment:
        fragment = "***"
    return f"{base}{question_mark}{query}{hash_mark}{fragment}"


# A URL inside free text, such as an exception message. It ends at whitespace or a quote, and
# punctuation that closes the sentence around it stays outside.
_URL_IN_TEXT = re.compile(r"""[a-zA-Z][a-zA-Z0-9+.-]*://[^\s'"<>]*[^\s'"<>.,:;)\]}]""")


def redact_urls_in(text: str, *, api_key: str | None = None) -> str:
    """
    Apply :func:`redact_url` to every URL inside *text*, such as an SDK error message.

    With *api_key*, the key itself goes too: a proxy can echo the request headers in its error.
    URLs first: a key in a query hidden first would read "[REDACTED]", whose "]" ends the URL.
    """
    return _redact_secret(_URL_IN_TEXT.sub(lambda match: redact_url(match.group()), text), api_key)


def error_text(exc: BaseException, *, api_key: str | None = None) -> str:
    """
    Return the text of *exc* for a log or a report: URL secrets and the key hidden, then cut short.

    A gateway can answer with a whole HTML page, and an SDK error quotes all of it. The cut comes
    last: half a key would no longer match the key to hide.
    """
    return _truncate_for_log(redact_urls_in(str(exc), api_key=api_key))


def _with_causes(exc: BaseException) -> list[BaseException]:
    """Return *exc* and every exception its traceback shows as a cause or as the context."""
    found: list[BaseException] = []
    waiting: list[BaseException | None] = [exc]
    while waiting:
        error = waiting.pop()
        if error is not None and error not in found:
            found.append(error)
            waiting += [error.__cause__, error.__context__]
    return found


def scrubbed_traceback(exc: BaseException, *, api_key: str | None = None) -> str:
    """
    Return *exc*'s traceback, causes included, with the text of each cut by :func:`error_text`.

    An SDK error often wraps the transport's, and the wrapped one quotes the request URL: a
    traceback logged as it is would carry a key that the top message never shows.
    """
    text = "".join(traceback.format_exception(exc))
    # The longest first: an error often quotes its cause, and would no longer be found in one piece.
    for error in sorted(_with_causes(exc), key=lambda error: len(str(error)), reverse=True):
        text = text.replace(str(error), error_text(error, api_key=api_key))
    return redact_urls_in(text, api_key=api_key)


def sent_api_key(client: object) -> str | None:
    """Return the API key an SDK client sends, or None when it sends the placeholder or nothing."""
    key = getattr(client, "api_key", None)
    return key if isinstance(key, str) and key and key != _NO_API_KEY else None


def _validate_listing_url(url: str, *, event_prefix: str) -> None:
    """Reject malformed URLs before we hit the network."""
    safe_url = redact_url(url)
    try:
        parsed = urllib.parse.urlparse(url)
        _ = parsed.port  # a port that is not a number raises here, not deep inside httpx
    except ValueError as exc:
        msg = f"Invalid URL {safe_url}: {exc}"
        logger.error(f"{event_prefix}_invalid_url", url=safe_url, error=str(exc))
        raise ProviderError(msg) from None
    if parsed.scheme not in {"http", "https"}:
        msg = f"Invalid URL scheme {parsed.scheme!r} for {safe_url}"
        logger.error(f"{event_prefix}_invalid_scheme", url=safe_url, scheme=parsed.scheme)
        raise ProviderError(msg)
    if not parsed.netloc:
        msg = f"Missing host in URL {safe_url}"
        logger.error(f"{event_prefix}_missing_host", url=safe_url)
        raise ProviderError(msg)


def _redact_secret(text: str, secret: str | None) -> str:
    """Replace every occurrence of *secret* in *text* so it never reaches a log or exception."""
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def _fetch_listing(
    url: str,
    api_key: str | None,
    *,
    event_prefix: str,
) -> Mapping[str, object]:
    """GET *url* with an optional Bearer token; return the parsed JSON body."""
    headers = {"Accept": "application/json"}
    if api_key and not (api_key.isascii() and api_key.isprintable()):
        # The HTTP client's own error quotes the whole header, or is no HTTP error at all.
        msg = (
            "The API key has a character that no key can have, such as a curly quote or a line "
            "break. Copy it again."
        )
        logger.error(f"{event_prefix}_invalid_api_key")
        raise ProviderError(msg)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    safe_url = redact_url(url)
    try:
        response = httpx2.get(url, headers=headers, timeout=_LISTING_TIMEOUT_SECONDS)
    # InvalidURL is not an HTTPError: a bad host or port used to escape as a traceback.
    except (httpx2.HTTPError, httpx2.InvalidURL) as exc:
        # The message can quote the URL, user:password included, and the key.
        # redact_urls_in also catches the URL as httpx2 rewrote it (a default port dropped).
        # The URL first, then the key: a key in the URL's query, hidden first, would read
        # "[REDACTED]", whose "]" would end the URL early.
        safe_error = redact_urls_in(str(exc).replace(url, safe_url), api_key=api_key)
        logger.error(f"{event_prefix}_error", error=safe_error, url=safe_url)
        # from None: the raw exception would carry the secret text into a traceback.
        raise ProviderError(safe_error) from None

    if response.status_code != HTTPStatus.OK:
        # A misbehaving or malicious server can echo the request back, Authorization header and
        # URL included; hide the key and the URL's secrets before they reach a log or a message.
        body = _truncate_for_log(
            redact_urls_in(response.text.replace(url, safe_url), api_key=api_key),
        )
        logger.error(f"{event_prefix}_failed", status=response.status_code, url=safe_url, body=body)
        msg = f"HTTP {response.status_code} from {safe_url}: {body}"
        raise ProviderError(msg, status=response.status_code)

    try:
        data = response.json()
    except ValueError as exc:
        logger.error(f"{event_prefix}_invalid_json", error=str(exc), url=safe_url)
        raise ProviderError(str(exc)) from exc
    if not isinstance(data, Mapping):
        msg = f"Expected JSON object from {safe_url}, got {type(data).__name__}"
        logger.error(f"{event_prefix}_invalid_json_shape", url=safe_url, kind=type(data).__name__)
        raise ProviderError(msg)
    return data


# --- listing-URL builders -----------------------------------------------------------------------


def _with_path(base_url: str, path: str) -> str:
    """
    Return *base_url* with its path replaced, keeping its query string.

    A gateway can carry a key in the query (``.../v1?api-key=abc``). String joins dropped it, or put
    the new path after it.
    """
    parts = urllib.parse.urlsplit(base_url)
    return urllib.parse.urlunsplit(parts._replace(path=path, fragment=""))


def _openai_listing_url(base_url: str) -> str:
    """OpenAI-compatible servers list models at ``<base>/models``."""
    path = urllib.parse.urlsplit(base_url).path
    return _with_path(base_url, path.rstrip("/") + "/models")


def _ollama_listing_url(base_url: str) -> str:
    """
    Ollama lists models at ``/api/tags``, not the OpenAI-style ``/v1/models``.

    Strip a trailing ``/v1`` from the configured OpenAI-compatible URL first so the same base URL
    works for both inference and the model check.
    """
    path = urllib.parse.urlsplit(base_url).path.rstrip("/").removesuffix("/v1").rstrip("/")
    return _with_path(base_url, path + "/api/tags")


# --- listing parsers ----------------------------------------------------------------------------


def _openai_model_ids(listing: Mapping[str, object]) -> list[str]:
    """Read model ids from an OpenAI-style ``{"data": [{"id": ...}]}`` listing."""
    raw_data = listing.get("data", [])
    if not isinstance(raw_data, list):
        return []
    return [str(entry["id"]) for entry in raw_data if isinstance(entry, dict) and "id" in entry]


def _ollama_model_names(listing: Mapping[str, object]) -> list[str]:
    """Read model names from Ollama's ``{"models": [{"name": ...}]}`` listing."""
    raw_models = listing.get("models", [])
    if not isinstance(raw_models, list):
        return []
    return [
        str(entry["name"]) for entry in raw_models if isinstance(entry, dict) and "name" in entry
    ]


# --- provider factories -------------------------------------------------------------------------

# What a backend without a key sends instead, as pydantic-ai's own Ollama provider does.
_NO_API_KEY = "api-key-not-set"


# How often the OpenAI SDK sends a request again after a timeout, a lost connection, a 429, or a
# 5xx. Its own default is 2, and each try gets the full --timeout-seconds, so a 60 s timeout really
# meant about 3 minutes, and a hosted API billed the tries nobody counted. One quiet retry covers a
# dropped keep-alive connection; anything more is the pipeline's retry pass, which is visible.
SDK_MAX_RETRIES = 1


def _openai_client(base_url: str, api_key: str | None) -> AsyncOpenAI:
    """
    Build the SDK client one provider talks through, with its own connection pool.

    Never hand the SDK ``None`` for the key: it then reads ``OPENAI_API_KEY`` itself, and a real
    OpenAI key would go, as a Bearer token, to the LM Studio or llama.cpp host. Hosted OpenAI is
    unaffected: its key was already resolved from ``OPENAI_API_KEY`` before this point.

    The query of *base_url* (a gateway's key, say) goes to the SDK apart from the URL: the SDK puts
    the path of each request after whatever the URL ends with.
    """
    parts = urllib.parse.urlsplit(base_url)
    return AsyncOpenAI(
        base_url=urllib.parse.urlunsplit(parts._replace(query="", fragment="")),
        default_query=dict(urllib.parse.parse_qsl(parts.query, keep_blank_values=True)),
        api_key=api_key or _NO_API_KEY,
        max_retries=SDK_MAX_RETRIES,
    )


def _make_ollama(base_url: str, api_key: str | None) -> ChatProvider:
    """Build the native Ollama provider."""
    return OllamaProvider(openai_client=_openai_client(base_url, api_key))


def _make_openai(base_url: str, api_key: str | None) -> ChatProvider:
    """Build an OpenAI-compatible provider (LM Studio, llama.cpp, and hosted OpenAI use this)."""
    return OpenAIProvider(openai_client=_openai_client(base_url, api_key))


@dataclass(frozen=True, slots=True)
class ProviderBackend:
    """
    One vision-language backend's strategy: list models, parse them, build a provider.

    Instances are immutable and live in :data:`_BACKENDS`. The three callables are the only per-
    backend behavior; everything else (URL validation, fetch, membership check) is shared.
    """

    name: ProviderName
    # The human spelling, for anything user-facing (the GUI's combo box, doctor's output).
    label: str
    builtin_base_url: str
    build_listing_url: Callable[[str], str]
    parse_models: Callable[[Mapping[str, object]], list[str]]
    make_provider: Callable[[str, str | None], ChatProvider]
    # Hosted backends (real OpenAI) cannot work without a key; local ones default to None.
    requires_api_key: bool = False

    @property
    def default_base_url(self) -> str:
        """Return the active env base URL for this backend, or its built-in default."""
        return provider_env_base_url(self.name) or self.builtin_base_url

    @property
    def default_api_key(self) -> str | None:
        """Return the active env API key for this backend, or None when unset."""
        return provider_env_api_key(self.name)

    def resolve_api_key(self, override: str | None) -> str | None:
        """
        Return the explicit *override* if given, else this backend's default key.

        Without the space around it: a .env file with Windows line endings leaves a line break.
        """
        return (override or "").strip() or (self.default_api_key or "").strip() or None

    def list_models(self, base_url: str, api_key: str | None) -> list[str]:
        """Query the backend and return the model ids it currently exposes."""
        event_prefix = f"{self.name}_model_listing"
        # The base URL first: building the listing URL from a malformed one raises on its own.
        _validate_listing_url(base_url, event_prefix=event_prefix)
        url = self.build_listing_url(base_url)
        listing = _fetch_listing(url, api_key, event_prefix=event_prefix)
        return self.parse_models(listing)

    def validate_model(self, base_url: str, model_name: str, api_key: str | None) -> None:
        """Fail fast with :class:`ProviderError` when *model_name* is not available."""
        try:
            models = self.list_models(base_url, api_key)
        except ProviderError as exc:
            if not self.lists_no_models(base_url, exc):
                raise
            # Many OpenAI-compatible gateways serve /chat/completions only. A 404 there says
            # nothing about the model, so the run goes on, and the first request will tell.
            logger.warning(f"{self.name}_model_listing_not_found", url=redact_url(base_url))
            return
        if not self.serves(model_name, models):
            msg = f"Model {model_name!r} not available in {self.name} (available: {models})"
            logger.error(
                f"{self.name}_model_not_available",
                requested=model_name,
                available=models,
            )
            raise ProviderError(msg)
        logger.debug(f"{self.name}_model_validated", model=model_name)

    def lists_no_models(self, base_url: str, exc: ProviderError) -> bool:
        """
        Say whether *exc* is a custom OpenAI gateway that has no model listing at all.

        Only a 404 on a URL other than OpenAI's own: a 401 or 403 is a real auth problem.
        """
        custom = base_url.rstrip("/") != self.builtin_base_url.rstrip("/")
        return self.name == "openai" and custom and exc.status == HTTPStatus.NOT_FOUND

    def serves(self, model_name: str, models: list[str]) -> bool:
        """
        Say whether *model_name* is among the listed *models*, under any spelling the server takes.

        Ollama lists every model with its tag (``llava:latest``) but takes the bare name as that
        tag, so ``--model llava`` was refused although Ollama serves it. Shared with ``doctor`` and
        the GUI's connection test, so all three agree.
        """
        if model_name in models:
            return True
        return self.name == "ollama" and ":" not in model_name and f"{model_name}:latest" in models

    def build_provider(self, base_url: str, api_key: str | None) -> ChatProvider:
        """Construct the pydantic-ai provider for this backend."""
        return self.make_provider(base_url, api_key)


_BACKENDS: frozendict[str, ProviderBackend] = frozendict(
    {
        backend.name: backend
        for backend in (
            ProviderBackend(
                name="ollama",
                label="Ollama",
                builtin_base_url=BUILTIN_OLLAMA_BASE_URL,
                build_listing_url=_ollama_listing_url,
                parse_models=_ollama_model_names,
                make_provider=_make_ollama,
            ),
            ProviderBackend(
                name="lmstudio",
                label="LM Studio",
                builtin_base_url=BUILTIN_LMSTUDIO_BASE_URL,
                build_listing_url=_openai_listing_url,
                parse_models=_openai_model_ids,
                make_provider=_make_openai,
            ),
            ProviderBackend(
                name="llamacpp",
                label="llama.cpp",
                builtin_base_url=BUILTIN_LLAMACPP_BASE_URL,
                build_listing_url=_openai_listing_url,
                parse_models=_openai_model_ids,
                make_provider=_make_openai,
            ),
            ProviderBackend(
                name="openai",
                label="OpenAI",
                builtin_base_url=BUILTIN_OPENAI_BASE_URL,
                build_listing_url=_openai_listing_url,
                parse_models=_openai_model_ids,
                make_provider=_make_openai,
                requires_api_key=True,
            ),
        )
    },
)

# Names in CLI/registration order, handy for help text and the consistency test.
PROVIDER_NAMES: tuple[str, ...] = tuple(_BACKENDS)

# Human spellings of the internal names, for anything user-facing (GUI combo, doctor output).
PROVIDER_LABELS: frozendict[str, str] = frozendict(
    {name: backend.label for name, backend in _BACKENDS.items()},
)


def get_backend(name: str) -> ProviderBackend:
    """Look up a backend by name, raising :class:`ProviderError` for unknown names."""
    try:
        return _BACKENDS[name]
    except KeyError:
        msg = f"Unknown provider {name!r}; choose from {sorted(_BACKENDS)}"
        logger.error("unknown_provider", requested=name, available=sorted(_BACKENDS))
        raise ProviderError(msg) from None
