"""
Model calls against a real local HTTP/1.1 server: worker threads, keep-alive, and SDK retries.

The other tests stub the model call. These drive the real pydantic-ai agent and OpenAI SDK through a
socket, because both bugs here live in the HTTP layer: a connection pool shared between threads'
event loops, and retries the SDK sends on its own.
"""

import base64
import json
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic_ai import BinaryContent

from photo_tagger.ai import analyze_image_with_ai, client_of_agent, create_agent
from photo_tagger.pipeline import ProcessingOptions
from photo_tagger.pipeline.batch import (
    _BatchContext,
    _UsageAccumulator,
)
from photo_tagger.providers import SDK_MAX_RETRIES


_ANSWER = json.dumps(
    {"title": "A dog", "description": "A dog on grass.", "keywords": ["dog"], "hierarchies": []},
)
_PIXEL = BinaryContent(
    data=base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==",
    ),
    media_type="image/png",
)


class _Server(ThreadingHTTPServer):
    """Holds the per-test knobs the handler reads: how long to stall, and how many calls came."""

    delay = 0.0
    posts = 0
    lock = threading.Lock()


class _Handler(BaseHTTPRequestHandler):
    """An OpenAI-compatible chat endpoint that always calls the output tool with one answer."""

    protocol_version = "HTTP/1.1"  # keep-alive, where a shared pool goes wrong
    server: _Server

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 - the base name.
        """Stay quiet: the suite's output is pytest's."""

    def _send(self, payload: object) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Answer the model listing the agent checks first."""
        self._send({"object": "list", "data": [{"id": "m", "object": "model"}]})

    def do_POST(self) -> None:
        """Answer a chat completion with a tool call carrying the structured answer."""
        request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        with self.server.lock:
            self.server.posts += 1
        time.sleep(self.server.delay)
        tool = request["tools"][0]["function"]["name"]
        call = {"id": "c1", "type": "function", "function": {"name": tool, "arguments": _ANSWER}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        self._send(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )


_REAL_GET = httpx2.get


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Server]:
    """Serve the stub on a free local port for one test, and let the model listing reach it."""
    monkeypatch.setattr(httpx2, "get", _REAL_GET)
    srv = _Server(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def _url(srv: _Server) -> str:
    return f"http://127.0.0.1:{srv.server_address[1]}/v1"


def test_workers_each_get_an_agent_and_no_call_fails(server: _Server) -> None:
    """
    One agent shared by worker threads failed about a third of the calls on a keep-alive server.

    pydantic-ai runs each call on the thread's own event loop, and the shared connection pool is
    bound to whichever loop used it first ("bound to a different event loop").
    """
    server.delay = 0.01

    def build() -> object:
        return create_agent("lmstudio", "m", api_base_url=_url(server), api_key="k", retries=0)

    ctx = _BatchContext(
        agent=build(),  # type: ignore[arg-type]
        options=ProcessingOptions(),
        user_prompt="Describe the photo.",
        usage=_UsageAccumulator(),
        agent_factory=build,  # type: ignore[arg-type]
    )

    def one(_index: int) -> str:
        return analyze_image_with_ai(_PIXEL, ctx.thread_agent()).title

    with ThreadPoolExecutor(max_workers=4) as pool:
        titles = list(pool.map(one, range(32)))
    ctx.close_thread_agents()
    assert titles == ["A dog"] * 32


def test_the_workers_clients_are_closed_with_the_batch(server: _Server) -> None:
    """Their sockets lingered until garbage collection, and a watch piled them up."""

    def build() -> object:
        return create_agent("lmstudio", "m", api_base_url=_url(server), api_key="k", retries=0)

    ctx = _BatchContext(
        agent=build(),  # type: ignore[arg-type]
        options=ProcessingOptions(),
        user_prompt="",
        usage=_UsageAccumulator(),
        agent_factory=build,  # type: ignore[arg-type]
    )
    with ThreadPoolExecutor(max_workers=2) as pool:
        agents = list(pool.map(lambda _i: ctx.thread_agent(), range(2)))
        list(pool.map(lambda _i: analyze_image_with_ai(_PIXEL, ctx.thread_agent()), range(4)))

    ctx.close_thread_agents()

    clients = [client_of_agent(agent) for agent in agents]
    assert all(isinstance(client, AsyncOpenAI) and client.is_closed() for client in clients)


def test_the_main_thread_keeps_the_agent_it_was_given(server: _Server) -> None:
    """A serial run builds no second agent: the thread that made the batch uses the first one."""
    agent = create_agent("lmstudio", "m", api_base_url=_url(server), api_key="k", retries=0)
    ctx = _BatchContext(
        agent=agent,
        options=ProcessingOptions(),
        user_prompt="",
        usage=_UsageAccumulator(),
        agent_factory=lambda: pytest.fail("a serial run must not build an agent"),
    )
    assert ctx.thread_agent() is agent


def test_a_timed_out_call_is_sent_again_only_as_often_as_we_say(server: _Server) -> None:
    """
    The OpenAI SDK retries a timeout twice by default, each try with the full timeout.

    So --timeout-seconds 60 really allowed about three minutes, and a hosted API billed calls no one
    counted. The SDK now retries SDK_MAX_RETRIES times.
    """
    server.delay = 1.0
    agent = create_agent("lmstudio", "m", api_base_url=_url(server), api_key="k", retries=0)
    with pytest.raises(Exception):  # noqa: B017, PT011 - pydantic-ai wraps the timeout its own way.
        analyze_image_with_ai(_PIXEL, agent, timeout_seconds=0.2)
    assert server.posts == 1 + SDK_MAX_RETRIES
