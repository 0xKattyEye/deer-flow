"""Regression anchors: Slack and Discord attachment downloads must load TLS trust off-loop.

Constructing ``httpx.AsyncClient`` synchronously loads the system/certifi CA
bundle via ``ssl.create_default_context`` / ``SSLContext.load_verify_locations``.
Both ``SlackChannel._download_private_file`` and
``DiscordChannel._download_attachment`` run on the shared Gateway event loop, so
loading TLS trust inline stalls other coroutines on that loop.

Each test drives one real production attachment download entry point with only
the HTTP transport boundary replaced and records the thread identity of
``ssl.create_default_context`` explicitly because Blockbuster cannot intercept
the native OpenSSL loader call.
"""

from __future__ import annotations

import asyncio
import ssl
import threading

import httpx
import pytest

from app.channels.discord import DiscordChannel
from app.channels.message_bus import MessageBus
from app.channels.slack import SlackChannel

pytestmark = pytest.mark.asyncio


class _ByteStream(httpx.AsyncByteStream):
    def __init__(self, data: bytes) -> None:
        self._data = data

    async def __aiter__(self):
        yield self._data


async def test_slack_attachment_download_loads_tls_off_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_thread = threading.get_ident()
    original_create_context = ssl.create_default_context
    context_threads: list[int] = []
    send_threads: list[int] = []
    auth_headers: list[str] = []

    def record_context(*args, **kwargs):
        context_threads.append(threading.get_ident())
        return original_create_context(*args, **kwargs)

    async def fake_send(self: httpx.AsyncClient, request: httpx.Request, **kwargs) -> httpx.Response:
        send_threads.append(threading.get_ident())
        auth_headers.append(request.headers.get("authorization", ""))
        return httpx.Response(200, request=request, stream=_ByteStream(b"slack-bytes"))

    monkeypatch.setattr(ssl, "create_default_context", record_context)
    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    channel = SlackChannel(MessageBus(), {"bot_token": "xoxb-test"})
    content = await channel._download_private_file(
        "https://files.slack.com/files-pri/T1/download/report.pdf",
        "xoxb-test",
    )

    assert content == b"slack-bytes"
    assert len(context_threads) >= 1
    assert loop_thread not in context_threads
    assert send_threads == [loop_thread]
    assert auth_headers == ["Bearer xoxb-test"]


async def test_discord_attachment_download_loads_tls_off_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    loop_thread = threading.get_ident()
    original_create_context = ssl.create_default_context
    context_threads: list[int] = []
    send_threads: list[int] = []
    auth_headers: list[str] = []

    def record_context(*args, **kwargs):
        context_threads.append(threading.get_ident())
        return original_create_context(*args, **kwargs)

    async def fake_send(self: httpx.AsyncClient, request: httpx.Request, **kwargs) -> httpx.Response:
        send_threads.append(threading.get_ident())
        auth_headers.append(request.headers.get("authorization", ""))
        return httpx.Response(200, request=request, stream=_ByteStream(b"discord-bytes"))

    monkeypatch.setattr(ssl, "create_default_context", record_context)
    monkeypatch.setattr(httpx.AsyncClient, "send", fake_send)

    channel = DiscordChannel(MessageBus(), {"bot_token": "discord-bot-token"})
    content = await channel._download_attachment(
        "https://cdn.discordapp.com/attachments/1/2/report.pdf",
        "discord-bot-token",
    )

    assert content == b"discord-bytes"
    assert len(context_threads) >= 1
    assert loop_thread not in context_threads
    assert send_threads == [loop_thread]
    assert auth_headers == ["Bot discord-bot-token"]


@pytest.mark.parametrize("channel_kind", ["slack", "discord"])
async def test_attachment_download_cancellation_during_tls_load_leaks_no_client(
    channel_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    started = asyncio.Event()
    release = threading.Event()
    finished = threading.Event()
    original_create_context = ssl.create_default_context
    clients_created: list[httpx.AsyncClient] = []
    original_async_client = httpx.AsyncClient

    def slow_context(*args, **kwargs):
        assert threading.get_ident() != loop_thread, "TLS trust loading ran on the event loop thread"
        loop.call_soon_threadsafe(started.set)
        release.wait(timeout=5.0)
        try:
            return original_create_context(*args, **kwargs)
        finally:
            finished.set()

    def track_client(*args, **kwargs):
        client = original_async_client(*args, **kwargs)
        clients_created.append(client)
        return client

    monkeypatch.setattr(ssl, "create_default_context", slow_context)
    monkeypatch.setattr(httpx, "AsyncClient", track_client)

    if channel_kind == "slack":
        channel = SlackChannel(MessageBus(), {"bot_token": "xoxb-test"})
        coro = channel._download_private_file(
            "https://files.slack.com/files-pri/T1/download/report.pdf",
            "xoxb-test",
        )
    else:
        channel = DiscordChannel(MessageBus(), {"bot_token": "discord-bot-token"})
        coro = channel._download_attachment(
            "https://cdn.discordapp.com/attachments/1/2/report.pdf",
            "discord-bot-token",
        )

    task = asyncio.create_task(coro)
    try:
        await asyncio.wait_for(started.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        await asyncio.to_thread(finished.wait, 5.0)

    assert clients_created == []
