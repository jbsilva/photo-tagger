"""Vision-language agent setup and inference helpers."""

import asyncio
import contextlib
import ipaddress
import threading
import time
import urllib.parse
from collections.abc import Callable, Sequence

import pydantic_ai
from loguru import logger
from pydantic_ai import Agent, AgentRunResult, BinaryContent, ModelSettings
from pydantic_ai.exceptions import (
    IncompleteToolCall,
    OutputTokenLimitExceeded,
    UnexpectedModelBehavior,
)
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.usage import RunUsage, UsageLimits

from photo_tagger.config import (
    DEFAULT_FREQUENCY_PENALTY,
    DEFAULT_MAX_TOKENS,
    DEFAULT_OUTPUT_LANGUAGE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_SECONDS,
    DEFAULT_USER_PROMPT,
    PROVIDER_API_KEY_ENV,
    MediaKind,
    build_system_prompt,
)
from photo_tagger.errors import ProviderError
from photo_tagger.keywords import dedupe_keywords
from photo_tagger.models import GeneratedMetadata, InferenceResult
from photo_tagger.providers import SDK_MAX_RETRIES, ProviderName, get_backend, redact_url


# pydantic-ai greets a first run with a multi-line banner advertising observability. photo-tagger
# owns its output: that banner lands on stderr in the middle of a batch, between the log lines, and
# in the terminal behind the GUI window, none of which asked for it. Set here rather
# than through the PYDANTIC_AI_NO_BANNER environment variable so it holds for every way the app is
# started, and in this module because every path that builds an Agent imports it.
pydantic_ai.BANNER_ENABLED = False  # ty: ignore[invalid-assignment] - it infers Literal[True]


def build_chat_model(
    provider_name: ProviderName,
    model_name: str,
    *,
    api_base_url: str | None,
    api_key: str | None,
    validate: bool = True,
) -> OpenAIChatModel:
    """
    Resolve a backend, check the model is served, and return the chat model to build an Agent on.

    Split out of :func:`create_agent` because the provider plumbing (URL defaults, key resolution,
    the served-model check) is the same whatever the agent is for. The vocabulary organizer builds a
    text-only agent with a different output schema on top of this.

    *validate* False skips the served-model check, for a worker thread's own copy of a model the
    batch already checked: one ``GET /models`` per thread could trip a rate limit mid-batch.
    """
    backend = get_backend(provider_name)
    resolved_url = api_base_url or backend.default_base_url
    safe_url = redact_url(resolved_url)
    if api_base_url is None:
        logger.debug("using_default_provider_url", url=safe_url)
    logger.info(
        "provider_config_resolved",
        provider=provider_name,
        url=safe_url,
        model=model_name,
    )

    resolved_api_key = backend.resolve_api_key(api_key)
    if backend.requires_api_key and not resolved_api_key:
        env_name = PROVIDER_API_KEY_ENV.get(provider_name, "the provider's API key variable")
        msg = (
            f"Provider {provider_name!r} requires an API key. Set {env_name}, or give a key "
            "(--api-key, or the window's API key field)."
        )
        logger.error("provider_api_key_required", provider=provider_name)
        raise ProviderError(msg)

    if not validate:
        return OpenAIChatModel(
            model_name=model_name,
            provider=backend.build_provider(resolved_url, resolved_api_key),
        )
    if resolved_api_key and _sends_in_clear(resolved_url):
        # The key travels as a Bearer token: over plain HTTP, anyone on the network can read it.
        logger.warning("api_key_sent_over_plain_http", url=safe_url)
    backend.validate_model(resolved_url, model_name, resolved_api_key)
    provider = backend.build_provider(resolved_url, resolved_api_key)
    return OpenAIChatModel(model_name=model_name, provider=provider)


# The loop each worker thread runs its model calls on, shared by every pool that thread uses. A
# thread that analyzed a photo and then a video got a second loop from the video pool, set as its
# current one, and its photo client's keep-alive connections were then driven from the wrong loop
# ("bound to a different event loop"). Each loop counts the pools that use it, and the last one to
# close it closes it: that may happen on another thread, after the workers are done.
class _ThreadLoop(threading.local):
    """The calling thread's shared loop, or None before its first pool asks for one."""

    loop: asyncio.AbstractEventLoop | None = None


_THREAD_LOOP = _ThreadLoop()
_LOOP_USERS: dict[asyncio.AbstractEventLoop, int] = {}
_LOOP_USERS_LOCK = threading.Lock()


def _acquire_thread_loop() -> asyncio.AbstractEventLoop:
    """Return the calling thread's shared loop, made on first use, and set it as current."""
    loop = _THREAD_LOOP.loop
    if loop is None or loop.is_closed():
        loop = asyncio.new_event_loop()
        _THREAD_LOOP.loop = loop
    asyncio.set_event_loop(loop)
    with _LOOP_USERS_LOCK:
        _LOOP_USERS[loop] = _LOOP_USERS.get(loop, 0) + 1
    return loop


def _release_loop(loop: asyncio.AbstractEventLoop) -> bool:
    """Drop one use of *loop*; return True when that was the last one and the loop may close."""
    with _LOOP_USERS_LOCK:
        left = _LOOP_USERS.get(loop, 1) - 1
        if left > 0:
            _LOOP_USERS[loop] = left
            return False
        _LOOP_USERS.pop(loop, None)
        return True


class ThreadLocalPool[T]:
    """
    One model (or agent) per worker thread, each on an event loop of its own, closed together.

    pydantic-ai runs a call on the calling thread's event loop, and a connection pool shared between
    those loops fails ("bound to a different event loop"), so each worker thread needs its own
    client. Those clients were never closed: their sockets lingered until the garbage collector
    found them, a watch or session run piled them up, and their ResourceWarnings broke unrelated
    tests. Here each thread gets a loop, set as the thread's loop before the first call (pydantic-ai
    then uses it), and :meth:`close` shuts each client on its own loop once the threads are done.
    Pools on the same thread share that thread's loop, and the last pool to close it closes it.
    """

    def __init__(self, build: Callable[[], T], client_of: Callable[[T], object]) -> None:
        """Make models with *build*; *client_of* names the SDK client a model talks through."""
        self._build = build
        self._client_of = client_of
        self._local = threading.local()
        self._made: list[tuple[asyncio.AbstractEventLoop, T]] = []
        self._lock = threading.Lock()

    def get(self) -> T:
        """Return the calling thread's model, built on first use."""
        made: T | None = getattr(self._local, "model", None)
        if made is None:
            loop = _acquire_thread_loop()
            try:
                made = self._build()
            except BaseException:
                if _release_loop(loop):
                    asyncio.set_event_loop(None)
                    loop.close()
                raise
            self._local.model = made
            with self._lock:
                self._made.append((loop, made))
        return made

    def close(self) -> None:
        """
        Close every thread's client and loop.

        Call it once no worker uses them any more. A loop that is not running may be driven from
        another thread, which is how the clients are closed after the pool has finished. Nothing
        here may fail a run that is over.
        """
        with self._lock:
            made, self._made = self._made, []
            # A thread that asks again after this builds afresh: its old model's client is closed.
            self._local = threading.local()
        for loop, model in made:
            close = getattr(self._client_of(model), "close", None)
            last = _release_loop(loop)
            if loop.is_running() or loop.is_closed():
                continue
            if close is not None:
                with contextlib.suppress(Exception):
                    loop.run_until_complete(close())
            if last:
                loop.close()


def close_on_current_loop(client: object) -> None:
    """
    Close an SDK *client* on the calling thread's event loop, the one its calls ran on.

    Best effort, never raising: there is nothing left to do with a client being closed, and a loop
    that is gone (or running) leaves the client to the garbage collector.
    """
    close = getattr(client, "close", None)
    if close is None:
        return
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return
    if loop.is_running() or loop.is_closed():
        return
    with contextlib.suppress(Exception):
        loop.run_until_complete(close())


def close_thread_loop() -> None:
    """
    Close the calling thread's event loop, the one pydantic-ai's ``run_sync`` made for it.

    A worker thread of the GUI lives for one run: its loop, and the sockets behind it, were left to
    the garbage collector, one more per run. Close the clients first (see
    :func:`close_on_current_loop`); a loop that is running, or none at all, is left alone.
    """
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        return
    if loop.is_running():
        return
    if not loop.is_closed():
        loop.close()
    asyncio.set_event_loop(None)


def client_of_model(model: object) -> object:
    """Return the SDK client an ``OpenAIChatModel`` talks through, or None."""
    return getattr(model, "client", None)


def client_of_agent(agent: object) -> object:
    """Return the SDK client an agent's model talks through, or None."""
    return client_of_model(getattr(agent, "model", None))


def _sends_in_clear(url: str) -> bool:
    """
    Say whether *url* is plain HTTP to another machine, where a key can be read on the way.

    A URL too broken to name a host says False: validate_model refuses it next, with a clear error.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return False
    host = host.removesuffix(".")  # "localhost." is the same name, fully qualified
    if parts.scheme != "http" or host in {"", "localhost"} or host.endswith(".localhost"):
        return False  # RFC 6761: every name under localhost is the machine itself
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return True  # a name other than localhost may resolve anywhere
    mapped = getattr(address, "ipv4_mapped", None)  # ::ffff:127.0.0.1 is the IPv4 loopback
    return not (address.is_loopback or (mapped is not None and mapped.is_loopback))


def create_agent(  # noqa: PLR0913 - each kwarg is an independent provider/agent knob
    provider_name: ProviderName,
    model_name: str,
    *,
    api_base_url: str | None,
    api_key: str | None,
    retries: int,
    output_language: str = DEFAULT_OUTPUT_LANGUAGE,
    validate: bool = True,
    media: MediaKind = "photo",
) -> Agent[None, GeneratedMetadata]:
    """
    Build a configured pydantic-ai Agent backed by the requested provider.

    *output_language* is the language the system prompt asks for in every generated field (title,
    description, keywords, hierarchy segments). *validate* is passed to :func:`build_chat_model`.
    *media* picks the system prompt's wording: the agent bakes it in, so a video needs an agent of
    its own.
    """
    chat_model = build_chat_model(
        provider_name,
        model_name,
        api_base_url=api_base_url,
        api_key=api_key,
        validate=validate,
    )
    logger.debug("agent_output_language", output_language=output_language)
    # pydantic-ai's Agent constructor does not propagate `output_type` into its
    # generic, so static analyzers see `Agent[None, str]` while the runtime
    # object actually decodes `GeneratedMetadata`. The two suppressions below
    # cover the type checkers' view of the constructor arg and pycroscope's view of the
    # return type respectively.
    return Agent(  # static analysis: ignore[incompatible_return_value]
        chat_model,
        output_type=GeneratedMetadata,  # type: ignore[arg-type]
        retries=retries,
        system_prompt=build_system_prompt(output_language, media),
    )


def _extract_usage(usage: object | None) -> tuple[int, int, int]:
    """Pull (input, output, total) token counts off a pydantic-ai RunUsage if present."""
    if usage is None:
        return (0, 0, 0)
    return (
        int(getattr(usage, "input_tokens", 0) or 0),
        int(getattr(usage, "output_tokens", 0) or 0),
        int(getattr(usage, "total_tokens", 0) or 0),
    )


# Attribute name used to smuggle partial usage onto an exception (see _attach_partial_usage).
# Namespaced to avoid ever colliding with an attribute the exception's own class defines.
_PARTIAL_USAGE_ATTR = "_photo_tagger_partial_usage"


def _attach_partial_usage(exc: BaseException, usage: RunUsage) -> None:
    """
    Best-effort: stash *usage*'s token counts on *exc* before it propagates.

    pydantic-ai retries invalid structured output internally (up to the agent's configured retry
    count) before giving up; each attempt is a real, billed request even though the run as a whole
    raises. ``result.usage`` is unavailable on a raised run (there is no ``result``), so this is the
    only way the caller can still count those tokens instead of silently losing them from the batch
    summary.
    """
    # A handful of exception types use __slots__ and reject new attributes. Losing the partial
    # count in that rare case is strictly better than crashing the failure path over it.
    with contextlib.suppress(AttributeError):
        setattr(exc, _PARTIAL_USAGE_ATTR, _extract_usage(usage))


def partial_usage_from(exc: BaseException) -> tuple[int, int, int] | None:
    """Return the (input, output, total) tokens a failed analyze_image_with_ai call still burned."""
    return getattr(exc, _PARTIAL_USAGE_ATTR, None)


# How often a run that died on the token limit is simply asked again. The cap is only ever
# reached by a model that fell into a repetition loop (an endless "Animal<Animal" chain in the
# hierarchies field is the shape that shows up), which is a sampling accident: the very next
# attempt on the same photo almost always answers normally. pydantic-ai deliberately does not
# retry this one ("Don't retry if the token limit was exceeded, possibly during thinking"), so
# without this every loop costs the user a failed photo to notice and retry by hand.
_LENGTH_RETRIES = 2

# The attempts share one usage counter, so pydantic-ai's default cap of 50 requests per run could
# stop a photo whose own retries are well within bounds (3 attempts x 17 tries at --retries 16).
# The retries and the attempts already bound the calls, so the cap is off.
_NO_REQUEST_CAP = UsageLimits(request_limit=None)


def requests_per_photo(retries: int) -> int:
    """
    Return the most model requests one photo can take.

    Each attempt retries a bad answer *retries* times, a photo that ran past the token limit gets
    :data:`_LENGTH_RETRIES` more attempts, and the OpenAI SDK sends each request up to
    :data:`~photo_tagger.providers.SDK_MAX_RETRIES` more times after a timeout or a lost connection.
    """
    return (retries + 1) * (_LENGTH_RETRIES + 1) * (SDK_MAX_RETRIES + 1)


def _is_token_limit_failure(exc: BaseException) -> bool:
    """
    Say whether *exc* is the model running out of output budget mid-answer.

    Two shapes reach here. A cut-off tool call raises pydantic-ai's own ``IncompleteToolCall``. A
    server that drops the unparsable call before answering (LM Studio does) leaves nothing to point
    at, and pydantic-ai raises a plain ``UnexpectedModelBehavior`` whose message is the only thing
    distinguishing it, hence the text match. A miss costs nothing: the failure is raised as it is
    today.
    """
    # OutputTokenLimitExceeded covers both shapes in current pydantic-ai (IncompleteToolCall is
    # one). The text match stays for older releases, which raised a plain UnexpectedModelBehavior.
    if isinstance(exc, (OutputTokenLimitExceeded, IncompleteToolCall)):
        return True
    return isinstance(exc, UnexpectedModelBehavior) and "token limit" in str(exc)


def _run_with_length_retries(
    agent: Agent[None, GeneratedMetadata],
    message: list[str | BinaryContent],
    *,
    settings: ModelSettings,
    usage: RunUsage,
) -> AgentRunResult[GeneratedMetadata]:
    """
    Run the agent, asking again when the answer ran past the token limit.

    Every attempt shares one :class:`RunUsage`, so the tokens a discarded answer burned still reach
    the batch summary instead of vanishing with it.
    """
    for attempt in range(_LENGTH_RETRIES + 1):
        try:
            return agent.run_sync(
                message,
                model_settings=settings,
                output_type=GeneratedMetadata,
                usage=usage,
                usage_limits=_NO_REQUEST_CAP,
            )
        except Exception as exc:
            if attempt >= _LENGTH_RETRIES or not _is_token_limit_failure(exc):
                raise
            logger.warning(
                "inference_token_limit_retry",
                attempt=attempt + 1,
                max_tokens=settings.get("max_tokens"),
                error=str(exc),
            )
    # Unreachable: the loop either returns or raises on its last attempt.
    raise AssertionError


def _images(image_bytes: BinaryContent | Sequence[BinaryContent]) -> list[BinaryContent]:
    """Return the images of a request as a list, whether one came or several."""
    if isinstance(image_bytes, Sequence):
        return list(image_bytes)
    return [image_bytes]


def analyze_image_with_ai(  # noqa: PLR0913 - each kwarg is a distinct sampling knob; bundling adds indirection
    image_bytes: BinaryContent | Sequence[BinaryContent],
    agent: Agent[None, GeneratedMetadata],
    *,
    user_prompt: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    frequency_penalty: float = DEFAULT_FREQUENCY_PENALTY,
    thinking: bool = True,
) -> InferenceResult:
    """
    Generate a short title, description, and keywords using a vision-language model.

    *image_bytes* is one image, or several that go in the same request after the prompt (the
    frames of a video, in order).

    Returns:
        :class:`InferenceResult` carrying the model output plus per-call token usage and
        wall-clock seconds, so the pipeline can surface aggregate cost in the batch summary.
    """
    logger.info("analyzing_image_with_ai")
    started = time.perf_counter()
    prompt = user_prompt or DEFAULT_USER_PROMPT

    # Passed in (rather than left to default) so tokens from every internal attempt land here,
    # in place, even if the run as a whole raises: see _attach_partial_usage.
    run_usage = RunUsage()
    settings = OpenAIChatModelSettings(
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout_seconds,
    )
    # Left out at 0, which is no penalty anyway: reasoning models and some gateways refuse the
    # parameter outright, and 0 is how a user turns it off for them.
    if frequency_penalty:
        settings["frequency_penalty"] = frequency_penalty
    # Sent only to turn thinking off: a hosted model that does not reason refuses the parameter.
    if not thinking:
        settings["openai_reasoning_effort"] = "none"
    try:
        result = _run_with_length_retries(
            agent,
            [prompt, *_images(image_bytes)],
            settings=settings,
            usage=run_usage,
        )
    except Exception as exc:
        _attach_partial_usage(exc, run_usage)
        raise
    elapsed = round(time.perf_counter() - started, 3)
    usage_obj = None
    try:
        usage_obj = result.usage
    except AttributeError as exc:
        logger.debug("ai_usage_unavailable", error=str(exc))
    input_tokens, output_tokens, total_tokens = _extract_usage(usage_obj)
    logger.info(
        "ai_inference_completed",
        seconds=elapsed,
        temperature=temperature,
        max_tokens=max_tokens,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
    )
    logger.debug(
        "ai_generated_metadata",
        title=result.output.title,
        description=result.output.description,
        keywords=result.output.keywords,
        hierarchies=result.output.hierarchies,
    )
    # Fold the dedicated hierarchy chains into the keyword list. Downstream (merge_keywords,
    # the writer, the GUI) already parses the '<' form, so everything else stays unchanged; the
    # chains just need to reach it. Models repeat keywords now and then, so duplicates are
    # collapsed here, before anything shows or counts them.
    keywords = dedupe_keywords([*result.output.keywords, *result.output.hierarchies])
    return InferenceResult(
        title=result.output.title,
        description=result.output.description,
        keywords=keywords,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        seconds=elapsed,
    )
