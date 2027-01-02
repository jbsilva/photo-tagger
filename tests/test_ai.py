"""Tests for AI agent wiring that don't require a live model."""

import threading
from http import HTTPStatus
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx2
import pydantic_ai
import pytest
from pydantic_ai import Agent, BinaryContent
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from photo_tagger import ai as ai_module
from photo_tagger.config import DEFAULT_USER_PROMPT, build_system_prompt
from photo_tagger.errors import ProviderError
from photo_tagger.models import GeneratedMetadata
from photo_tagger.providers import get_backend


class _DummyResponse:
    def __init__(self, status_code: int, payload: Any) -> None:  # noqa: ANN401
        self.status_code = status_code
        self._payload = payload

    def json(self) -> Any:  # noqa: ANN401
        return self._payload

    @property
    def text(self) -> str:
        return repr(self._payload)


def _patch_listing(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> list[tuple[str, dict[str, str]]]:
    """Make every model-listing request return *payload* with a 200, recording (url, headers)."""
    requests: list[tuple[str, dict[str, str]]] = []

    def fake_get(url: str, *, headers: dict[str, str], timeout: float) -> _DummyResponse:
        requests.append((url, headers))
        return _DummyResponse(HTTPStatus.OK, payload)

    monkeypatch.setattr(httpx2, "get", fake_get)
    return requests


def test_importing_ai_disables_the_pydantic_ai_banner() -> None:
    """Importing the agent module is enough to keep pydantic-ai's first-run banner off stderr."""
    assert pydantic_ai.BANNER_ENABLED is False


# ---------------------------------------------------------------------------
# create_agent wiring
# ---------------------------------------------------------------------------


def test_create_agent_ollama_validates_and_builds_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_agent('ollama') validates against Ollama's native /api/tags listing."""
    requests = _patch_listing(monkeypatch, {"models": [{"name": "test-model"}]})
    agent = ai_module.create_agent(
        "ollama",
        "test-model",
        api_base_url="http://localhost:11434/v1",
        api_key=None,
        retries=2,
    )
    assert agent is not None
    assert [url for url, _ in requests] == ["http://localhost:11434/api/tags"]


def test_a_worker_s_agent_skips_the_model_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The batch checked the model once; a GET /models per worker thread could hit a rate limit."""
    requests = _patch_listing(monkeypatch, {"models": [{"name": "test-model"}]})
    agent = ai_module.create_agent(
        "ollama",
        "test-model",
        api_base_url="http://localhost:11434/v1",
        api_key=None,
        retries=2,
        validate=False,
    )
    assert agent is not None
    assert requests == []


def test_create_agent_lmstudio_validates_and_builds_agent(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_agent('lmstudio') validates against the OpenAI-style /v1/models listing."""
    requests = _patch_listing(monkeypatch, {"data": [{"id": "test-model"}]})
    agent = ai_module.create_agent(
        "lmstudio",
        "test-model",
        api_base_url="http://localhost:1234/v1",
        api_key=None,
        retries=1,
    )
    assert agent is not None
    assert [url for url, _ in requests] == ["http://localhost:1234/v1/models"]


def test_create_agent_system_prompt_follows_output_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The output language lands in the system prompt handed to the Agent."""
    _patch_listing(monkeypatch, {"data": [{"id": "test-model"}]})
    captured: dict[str, Any] = {}
    # The real class comes from pydantic_ai; ai.py's import of it is not a re-export.
    from pydantic_ai import Agent  # noqa: PLC0415

    def spying_agent(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        captured.update(kwargs)
        return Agent(*args, **kwargs)

    monkeypatch.setattr(ai_module, "Agent", spying_agent)
    ai_module.create_agent(
        "lmstudio",
        "test-model",
        api_base_url="http://localhost:1234/v1",
        api_key=None,
        retries=1,
        output_language="German",
    )
    assert "German" in captured["system_prompt"]
    assert "English" not in captured["system_prompt"]


def test_create_agent_openai_validates_with_supplied_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """create_agent('openai') sends the supplied key as a bearer token to the listing."""
    requests = _patch_listing(monkeypatch, {"data": [{"id": "gpt-4o-mini"}]})
    agent = ai_module.create_agent(
        "openai",
        "gpt-4o-mini",
        api_base_url="https://api.openai.com/v1",
        api_key="sk-test",
        retries=1,
    )
    assert agent is not None
    url, headers = requests[0]
    assert url == "https://api.openai.com/v1/models"
    assert headers.get("Authorization") == "Bearer sk-test"


def test_create_agent_openai_without_key_fails_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """The hosted OpenAI backend refuses to run without a key, before any network call."""

    def explode(*_args: object, **_kwargs: object) -> Any:  # noqa: ANN401
        msg = "httpx2.get must not be called when the key is missing"
        raise AssertionError(msg)

    monkeypatch.setattr(httpx2, "get", explode)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    # The message names the variable this backend reads, not one every backend shares.
    with pytest.raises(ProviderError, match="Set OPENAI_API_KEY"):
        ai_module.create_agent(
            "openai",
            "gpt-4o-mini",
            api_base_url=None,
            api_key=None,
            retries=1,
        )


def test_create_agent_uses_default_url_when_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """When api_base_url is None, the backend's default URL is what gets validated against."""
    default_url = get_backend("ollama").default_base_url
    requests = _patch_listing(monkeypatch, {"models": [{"name": "m"}]})
    agent = ai_module.create_agent(
        "ollama",
        "m",
        api_base_url=None,
        api_key=None,
        retries=0,
    )
    assert agent is not None
    assert requests[0][0].startswith(default_url.removesuffix("/v1"))


# ---------------------------------------------------------------------------
# analyze_image_with_ai
# ---------------------------------------------------------------------------


# (input_tokens, output_tokens, total_tokens) the stub result reports.
_STUB_USAGE = (100, 20, 120)


def _stub_image() -> Any:  # noqa: ANN401
    """Return a tiny BinaryContent payload matching analyze_image_with_ai's signature."""
    from pydantic_ai import BinaryContent  # noqa: PLC0415

    return BinaryContent(data=b"\xff\xd8stub", media_type="image/jpeg")


class _StubAgent:
    """Capture run_sync's inputs and return a canned pydantic-ai result shape."""

    def __init__(self, output: Any) -> None:  # noqa: ANN401
        self._output = output
        self.calls: list[dict[str, Any]] = []

    def run_sync(
        self,
        prompt_parts: list[Any],
        *,
        model_settings: Any,  # noqa: ANN401
        output_type: Any,  # noqa: ANN401
        usage: Any = None,  # noqa: ANN401
        usage_limits: Any = None,  # noqa: ANN401, ARG002 - accepted as the real agent does.
    ) -> Any:  # noqa: ANN401
        self.calls.append(
            {
                "parts": prompt_parts,
                "settings": model_settings,
                "output_type": output_type,
                "usage": usage,
            },
        )
        input_tokens, output_tokens, total_tokens = _STUB_USAGE
        return SimpleNamespace(
            output=self._output,
            usage=SimpleNamespace(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens,
            ),
        )


def test_analyze_image_folds_hierarchies_and_dedupes_keywords() -> None:
    """
    The model's hierarchy chains join the keyword list, with case-insensitive repeats collapsed.

    The rest of the pipeline (merging, writing, the GUI) only ever sees InferenceResult.keywords, so
    dropping the fold here would silently lose every hierarchy the model produced.
    """
    output = GeneratedMetadata(
        title="A Title",
        description="A description.",
        keywords=["Duck", "duck", "Sky"],
        hierarchies=["Duck<Bird<Animal"],
    )
    agent = _StubAgent(output)

    result = ai_module.analyze_image_with_ai(
        image_bytes=_stub_image(),
        agent=agent,  # type: ignore[arg-type, ty:invalid-argument-type]
        user_prompt="Describe.",
    )

    usage = (result.input_tokens, result.output_tokens, result.total_tokens)

    assert result.keywords == ["Duck", "Sky", "Duck<Bird<Animal"]
    assert (result.title, result.description) == ("A Title", "A description.")
    assert usage == _STUB_USAGE
    assert result.seconds >= 0.0


def test_analyze_image_forwards_sampling_settings_and_prompt() -> None:
    """Every sampling knob reaches run_sync's ModelSettings; the image rides in the prompt."""
    output = GeneratedMetadata(title="T", description="D", keywords=["K"])
    agent = _StubAgent(output)

    image = _stub_image()
    ai_module.analyze_image_with_ai(
        image_bytes=image,
        agent=agent,  # type: ignore[arg-type, ty:invalid-argument-type]
        user_prompt="Describe this photo.",
        temperature=0.7,
        max_tokens=333,
        timeout_seconds=42.0,
        frequency_penalty=1.5,
    )

    call = agent.calls[0]
    assert call["parts"] == ["Describe this photo.", image]
    forwarded = {
        key: call["settings"][key]
        for key in ("temperature", "max_tokens", "timeout", "frequency_penalty")
    }
    assert forwarded == {
        "temperature": 0.7,
        "max_tokens": 333,
        "timeout": 42.0,
        "frequency_penalty": 1.5,
    }
    assert call["output_type"] is GeneratedMetadata


def test_analyze_image_falls_back_to_the_default_prompt() -> None:
    """An empty user prompt falls back to DEFAULT_USER_PROMPT instead of sending nothing."""
    agent = _StubAgent(GeneratedMetadata(title="T", description="D", keywords=[]))
    ai_module.analyze_image_with_ai(image_bytes=_stub_image(), agent=agent, user_prompt="")  # type: ignore[arg-type, ty:invalid-argument-type]
    assert agent.calls[0]["parts"][0] == DEFAULT_USER_PROMPT


def test_analyze_image_survives_a_result_without_usage() -> None:
    """A result object lacking .usage degrades to zero token counts, not a crash."""

    class _NoUsageAgent(_StubAgent):
        def run_sync(self, prompt_parts: list[Any], **_kwargs: Any) -> Any:  # noqa: ANN401, ARG002
            class _Result:
                output = self._output

                @property
                def usage(self) -> Any:  # noqa: ANN401
                    msg = "no usage on this result"
                    raise AttributeError(msg)

            return _Result()

    agent = _NoUsageAgent(GeneratedMetadata(title="T", description="D", keywords=[]))
    result = ai_module.analyze_image_with_ai(
        image_bytes=_stub_image(),
        agent=agent,  # type: ignore[arg-type, ty:invalid-argument-type]
        user_prompt="p",
    )
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (0, 0, 0)


def test_analyze_image_attaches_partial_usage_when_the_call_fails() -> None:
    """
    Tokens burned by attempts pydantic-ai retried internally before giving up are not lost.

    Regression test: analyze_image_with_ai only ever read usage off a successful result, so a run
    that raised after several billed-but-invalid attempts discarded their token cost entirely.
    """

    class _FailingAgent:
        def run_sync(self, *_a: Any, usage: Any, **_kw: Any) -> Any:  # noqa: ANN401
            # Simulates pydantic-ai folding a rejected attempt's usage into the passed-in
            # RunUsage before ultimately giving up and raising.
            usage.input_tokens = 50
            usage.output_tokens = 10
            msg = "model returned invalid structured output"
            raise ValueError(msg)

    image = _stub_image()
    agent = _FailingAgent()

    with pytest.raises(ValueError, match="invalid structured output") as exc_info:
        ai_module.analyze_image_with_ai(
            image_bytes=image,
            agent=agent,  # type: ignore[arg-type, ty:invalid-argument-type]
            user_prompt="Describe.",
        )

    assert ai_module.partial_usage_from(exc_info.value) == (50, 10, 60)


def test_partial_usage_from_returns_none_when_nothing_was_attached() -> None:
    """A plain exception unrelated to analyze_image_with_ai carries no partial usage."""
    assert ai_module.partial_usage_from(ValueError("boom")) is None


# ---------------------------------------------------------------------------
# _extract_usage
# ---------------------------------------------------------------------------


def test_extract_usage_returns_zeros_for_none() -> None:
    """None usage object returns (0, 0, 0)."""
    assert ai_module._extract_usage(None) == (0, 0, 0)  # noqa: SLF001


def test_extract_usage_reads_attributes() -> None:
    """Usage attributes are converted to ints."""
    usage = MagicMock(input_tokens=10, output_tokens=5, total_tokens=15)
    assert ai_module._extract_usage(usage) == (10, 5, 15)  # noqa: SLF001


def test_extract_usage_handles_none_attributes() -> None:
    """None attribute values are coerced to 0."""
    usage = MagicMock(input_tokens=None, output_tokens=None, total_tokens=None)
    assert ai_module._extract_usage(usage) == (0, 0, 0)  # noqa: SLF001


# The two shapes a run that outgrew its output budget arrives in; see _is_token_limit_failure.
_LENGTH_MESSAGE = (
    "Model token limit (1200) exceeded before any response was generated. Increase the "
    "`max_tokens` model setting, or simplify the prompt to result in a shorter response."
)


class _LoopingAgent(_StubAgent):
    """Runs out of output budget *failures* times, then answers normally."""

    def __init__(self, output: Any, failures: int, error: BaseException) -> None:  # noqa: ANN401
        super().__init__(output)
        self.failures = failures
        self.error = error
        self.attempts = 0

    def run_sync(self, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        self.attempts += 1
        if self.attempts <= self.failures:
            usage = kwargs.get("usage")
            if usage is not None:
                # Every discarded attempt still burned its whole budget.
                usage.output_tokens = getattr(usage, "output_tokens", 0) + 1200
            raise self.error
        return super().run_sync(*args, **kwargs)


def _metadata() -> GeneratedMetadata:
    """Build a plain, valid model answer."""
    return GeneratedMetadata(
        title="A Title",
        description="A description.",
        keywords=["Duck"],
        hierarchies=["Duck<Bird<Animal"],
    )


@pytest.mark.parametrize(
    "error",
    [
        pydantic_ai.exceptions.UnexpectedModelBehavior(_LENGTH_MESSAGE),
        pydantic_ai.exceptions.IncompleteToolCall("Model token limit (1200) exceeded while ..."),
    ],
)
def test_analyze_image_retries_a_run_that_hit_the_token_limit(error: BaseException) -> None:
    """
    A repetition loop is a sampling accident, so the photo is simply asked again.

    pydantic-ai refuses to retry this one itself, which left every loop as a failed photo for the
    user to spot and retry by hand.
    """
    agent = _LoopingAgent(_metadata(), failures=1, error=error)

    result = ai_module.analyze_image_with_ai(image_bytes=_stub_image(), agent=agent)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert agent.attempts == 2  # noqa: PLR2004 - one loop, then the answer.
    assert result.title == "A Title"


def test_analyze_image_gives_up_after_the_retry_budget() -> None:
    """A photo that fails every time still reports the failure rather than looping forever."""
    error = pydantic_ai.exceptions.UnexpectedModelBehavior(_LENGTH_MESSAGE)
    agent = _LoopingAgent(_metadata(), failures=99, error=error)
    image = _stub_image()

    with pytest.raises(pydantic_ai.exceptions.UnexpectedModelBehavior):
        ai_module.analyze_image_with_ai(image_bytes=image, agent=agent)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert agent.attempts == ai_module._LENGTH_RETRIES + 1  # noqa: SLF001 - the budget under test.


def test_analyze_image_counts_the_tokens_a_retried_loop_burned() -> None:
    """The discarded attempt's tokens reach the summary; they were spent either way."""
    error = pydantic_ai.exceptions.UnexpectedModelBehavior(_LENGTH_MESSAGE)
    agent = _LoopingAgent(_metadata(), failures=99, error=error)
    image = _stub_image()

    with pytest.raises(pydantic_ai.exceptions.UnexpectedModelBehavior) as exc_info:
        ai_module.analyze_image_with_ai(image_bytes=image, agent=agent)  # type: ignore[arg-type, ty:invalid-argument-type]

    partial = ai_module.partial_usage_from(exc_info.value)
    assert partial is not None
    # Three attempts, each burning the full budget.
    assert partial[1] == 3 * 1200


def test_analyze_image_does_not_retry_an_unrelated_failure() -> None:
    """Only the token-limit shape is retried; everything else fails on the first attempt."""
    agent = _LoopingAgent(_metadata(), failures=1, error=ValueError("connection reset"))
    image = _stub_image()

    with pytest.raises(ValueError, match="connection reset"):
        ai_module.analyze_image_with_ai(image_bytes=image, agent=agent)  # type: ignore[arg-type, ty:invalid-argument-type]

    assert agent.attempts == 1


def test_requests_per_photo_counts_retries_and_length_attempts() -> None:
    """Five retries per attempt, three attempts: eighteen requests at most."""
    assert ai_module.requests_per_photo(5) == 36  # noqa: PLR2004 - (5 + 1) x (2 + 1) x (1 + 1)


def test_a_run_is_not_capped_by_pydantic_ai_request_limit() -> None:
    """The attempts share one usage counter, so the default cap of 50 must not stop a photo."""
    assert ai_module._NO_REQUEST_CAP.request_limit is None  # noqa: SLF001 - the setting under test.


@pytest.mark.parametrize(
    ("url", "in_clear"),
    [
        ("http://lan-box:1234/v1", True),
        ("http://192.168.1.5:1234/v1", True),
        ("http://localhost:1234/v1", False),
        ("http://127.0.0.1:1234/v1", False),
        ("http://[::1]:1234/v1", False),
        ("http://localhost.:1234/v1", False),
        ("http://ollama.localhost:1234/v1", False),
        ("http://[::ffff:127.0.0.1]:1234/v1", False),
        ("http://[::ffff:192.168.1.5]:1234/v1", True),
        ("http://notlocalhost:1234/v1", True),
        ("https://api.openai.com/v1", False),
        # Too broken to name a host: validate_model refuses these next, with a clear message.
        ("http://[::1/v1", False),
        ("http:///v1", False),
    ],
)
def test_a_key_over_plain_http_to_another_machine_is_flagged(url: str, *, in_clear: bool) -> None:
    """Over plain HTTP, the Bearer token can be read by anyone on the network."""
    assert ai_module._sends_in_clear(url) is in_clear  # noqa: SLF001


def test_a_token_limit_is_recognized_by_its_class_not_only_its_text() -> None:
    """Pydantic-ai raises OutputTokenLimitExceeded; a reworded message must not hide it."""
    from pydantic_ai.exceptions import OutputTokenLimitExceeded  # noqa: PLC0415

    assert ai_module._is_token_limit_failure(OutputTokenLimitExceeded("ran out"))  # noqa: SLF001


def test_a_thread_model_that_fails_to_build_leaves_no_open_loop() -> None:
    """The loop made for the thread was never closed when the build raised."""
    import asyncio  # noqa: PLC0415

    loops: list[asyncio.AbstractEventLoop] = []

    def build() -> object:
        loops.append(asyncio.get_event_loop())
        msg = "no such model"
        raise ProviderError(msg)

    holder = ai_module.ThreadLocalPool(build, ai_module.client_of_model)
    raised: list[BaseException] = []

    def worker() -> None:
        try:
            holder.get()
        except ProviderError as exc:
            raised.append(exc)

    # On a worker thread, as in a run: on this one, get() would replace the loop an earlier test
    # left here, and that loop would warn as unclosed in whichever test ran next.
    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert raised
    assert loops[0].is_closed()


def test_close_thread_loop_closes_the_loop_a_run_left_behind() -> None:
    """A GUI worker thread kept its loop, and the sockets behind it, one more per run."""
    import asyncio  # noqa: PLC0415

    seen: list[asyncio.AbstractEventLoop] = []

    def worker() -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        seen.append(loop)
        ai_module.close_thread_loop()
        ai_module.close_thread_loop()  # a second call finds none, and does nothing

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert seen[0].is_closed()


def test_a_thread_asking_after_close_gets_a_new_model() -> None:
    """After close, the thread still held its old model, whose client was closed."""
    built: list[object] = []

    def build() -> object:
        built.append(object())
        return built[-1]

    holder = ai_module.ThreadLocalPool(build, ai_module.client_of_model)
    answers: list[object] = []

    def worker() -> None:
        answers.append(holder.get())
        holder.close()
        answers.append(holder.get())
        holder.close()

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert answers[0] is not answers[1]


def test_the_photo_and_video_pools_of_a_thread_share_one_loop() -> None:
    """
    A worker that analyzed a photo, then a video, drove its photo client from a second loop.

    The video pool set a new loop as the thread's current one, and the photo client's keep-alive
    connections, made on the first loop, failed there ("bound to a different event loop").
    """
    import asyncio  # noqa: PLC0415

    photos = ai_module.ThreadLocalPool(object, ai_module.client_of_model)
    videos = ai_module.ThreadLocalPool(object, ai_module.client_of_model)
    loops: list[asyncio.AbstractEventLoop] = []

    def worker() -> None:
        photos.get()
        loops.append(asyncio.get_event_loop())
        videos.get()
        loops.append(asyncio.get_event_loop())
        photos.get()  # the photo agent again, after the video
        loops.append(asyncio.get_event_loop())

    thread = threading.Thread(target=worker)
    thread.start()
    thread.join()

    assert loops[0] is loops[1] is loops[2]
    photos.close()
    assert not loops[0].is_closed()  # the video pool still has a client to close on it
    videos.close()
    assert loops[0].is_closed()


_IMAGE = BinaryContent(data=b"\xff\xd8\xff", media_type="image/jpeg")


def _function_agent(
    answers: list[tuple[dict[str, object] | None, str | None]],
) -> tuple[Agent[None, GeneratedMetadata], list[int]]:
    """
    Build the agent create_agent would, over a FunctionModel that replays *answers* in turn.

    Each answer is the tool call's arguments (None for a call cut off mid-argument) and the
    response's finish reason. The second list counts the model calls made.
    """
    calls: list[int] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        args, finish_reason = answers[len(calls)]
        calls.append(len(calls))
        tool = info.output_tools[0].name
        part = ToolCallPart(tool, args if args is not None else '{"title": "Osp')
        return ModelResponse(
            parts=[part],
            usage=RequestUsage(input_tokens=100, output_tokens=20),
            finish_reason=finish_reason,  # type: ignore[arg-type, ty:invalid-argument-type]
        )

    agent = Agent(
        FunctionModel(respond),
        output_type=GeneratedMetadata,  # type: ignore[arg-type]
        retries=1,
        system_prompt=build_system_prompt("English"),
    )
    return agent, calls  # type: ignore[return-value]


_VALID_ANSWER: dict[str, object] = {
    "title": "Osprey over the river",
    "description": "An osprey carries a fish over the river.",
    "keywords": ["Osprey", "River"],
    "hierarchies": ["Osprey<Bird<Animal"],
}


def test_a_real_agent_run_turns_the_tool_call_into_a_result() -> None:
    """The tool call's fields, its hierarchies folded into the keywords, and its real usage."""
    agent, calls = _function_agent([(_VALID_ANSWER, "stop")])

    result = ai_module.analyze_image_with_ai(_IMAGE, agent)

    assert len(calls) == 1
    assert result.title == "Osprey over the river"
    assert result.keywords == ["Osprey", "River", "Osprey<Bird<Animal"]
    assert (result.input_tokens, result.output_tokens) == (100, 20)


def test_an_answer_cut_off_at_the_token_limit_is_asked_again() -> None:
    """Pydantic-ai does not retry a cut-off answer; the tokens it burned still count."""
    agent, calls = _function_agent([(None, "length"), (_VALID_ANSWER, "stop")])

    result = ai_module.analyze_image_with_ai(_IMAGE, agent)

    assert len(calls) == 2  # noqa: PLR2004 - the cut-off answer and the one asked again
    assert result.title == "Osprey over the river"
    assert result.input_tokens == 200  # noqa: PLR2004 - both attempts, one usage counter


def test_an_invalid_answer_is_sent_back_once_for_a_valid_one() -> None:
    """A tool call that fails validation goes back to the model, within the agent's retries."""
    agent, calls = _function_agent(
        [({"title": "", "description": "x"}, "stop"), (_VALID_ANSWER, "stop")],
    )

    result = ai_module.analyze_image_with_ai(_IMAGE, agent)

    assert len(calls) == 2  # noqa: PLR2004 - the invalid answer and the retry
    assert result.description == "An osprey carries a fish over the river."


@pytest.mark.parametrize(("penalty", "sent"), [(0.0, False), (0.5, True)])
def test_a_zero_frequency_penalty_is_left_out_of_the_request(penalty: float, sent: bool) -> None:  # noqa: FBT001 - a parameter.
    """Reasoning models refuse frequency_penalty, and 0 is how a user turns it off for them."""
    seen_settings: list[dict[str, object]] = []

    def respond(_messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        seen_settings.append(dict(info.model_settings or {}))
        tool = info.output_tools[0].name
        return ModelResponse(
            parts=[ToolCallPart(tool, _VALID_ANSWER)],
            usage=RequestUsage(input_tokens=10, output_tokens=5),
            finish_reason="stop",
        )

    agent = Agent(
        FunctionModel(respond),
        output_type=GeneratedMetadata,  # type: ignore[arg-type]
        system_prompt=build_system_prompt("English"),
    )
    ai_module.analyze_image_with_ai(_IMAGE, agent, frequency_penalty=penalty)  # type: ignore[arg-type]
    assert ("frequency_penalty" in seen_settings[0]) is sent


@pytest.mark.parametrize(("thinking", "effort"), [(True, None), (False, "none")])
def test_reasoning_effort_is_sent_only_to_turn_thinking_off(
    thinking: bool,  # noqa: FBT001 - a parameter.
    effort: str | None,
) -> None:
    """A hosted model that does not reason refuses the parameter, so the default sends nothing."""
    agent = _StubAgent(GeneratedMetadata(title="T", description="D", keywords=[]))
    ai_module.analyze_image_with_ai(_IMAGE, agent, thinking=thinking)  # type: ignore[arg-type, ty:invalid-argument-type]
    assert agent.calls[0]["settings"].get("openai_reasoning_effort") == effort
