from __future__ import annotations

import asyncio
import json
from unittest.mock import Mock, call

import httpx
import pytest

from skydive_agent.config import LLMConfig
from skydive_agent.llm.client import UnifiedDualModeLLM
from skydive_agent.llm.request_metrics import count_requests


REMOTE = "https://model.example/v1"
TEXT = [{"role": "user", "content": "private-prompt"}]
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,YQ=="}}
HISTORY = [
    {"role": "user", "content": [IMAGE]},
    {"role": "assistant", "content": "previous"},
    {"role": "user", "content": [{"type": "text", "text": "next"}, IMAGE, IMAGE]},
]


def _llm(http, base=REMOTE, **kwargs):
    cfg = LLMConfig(base_url=base, api_key_cleared=True, **kwargs)
    return UnifiedDualModeLLM(cfg, http_client=http)


def _success(request):
    if request.method != "POST":
        return httpx.Response(404)
    if json.loads(request.content)["stream"]:
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n')
    return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})


def test_stream_history_and_reflection_rescue_count_before_transport(capsys, caplog):
    callback = Mock(side_effect=RuntimeError("private-callback-detail"))
    seen = []

    def handler(request):
        if request.method == "POST":
            seen.append(callback.call_count)
            if len(seen) == 2:
                return httpx.Response(200, json={"choices": [{"message": {"content": ""}}]})
        return _success(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = _llm(http)
            with count_requests(callback):
                assert [s async for s in llm.stream_fast_action(HISTORY)] == ["ok"]
                assert (await llm.reflect_low_thinking(HISTORY)).content == "ok"
                await llm.reflect_low_thinking(TEXT)

    asyncio.run(run())
    assert seen == [1, 2, 3, 4]
    assert callback.call_args_list == [call(1, 3), call(2, 6), call(3, 9), call(4, 9)]
    output = "".join(capsys.readouterr()) + caplog.text
    assert all(value not in output for value in ("private-prompt", "private-callback-detail", "YQ=="))


def test_dedup_cache_hit_then_stream_retry_only_counts_uploaded_images():
    callback = Mock()
    urls = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"image_dedup": True})
        if request.method == "POST":
            image = json.loads(request.content)["messages"][0]["content"][0]["image_url"]
            urls.append(image["url"])
            if len(urls) == 2:
                return httpx.Response(409, json={"missing_keys": [image["url"].removeprefix("cache://")]})
        return _success(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = _llm(http)
            with count_requests(callback):
                await llm.reflect_low_thinking(HISTORY[:1])
                assert [s async for s in llm.stream_fast_action(HISTORY[:1])] == ["ok"]
                await llm.release_remote_session()

    asyncio.run(run())
    assert urls[0] == urls[2] == IMAGE["image_url"]["url"]
    assert urls[1].startswith("cache://")
    assert callback.call_args_list == [call(1, 1), call(2, 1), call(3, 2)]


@pytest.mark.parametrize(
    "primary, fallback, expected",
    [
        ("http://127.0.0.1:8000", REMOTE, [call(1, 3)]),
        (REMOTE, "http://[::1]:8000", [call(1, 3)]),
        (REMOTE, "https://backup.example", [call(1, 3), call(2, 6)]),
    ],
)
def test_failed_attempt_and_fallback_use_each_actual_host(primary, fallback, expected):
    callback = Mock()

    def handler(request):
        if request.method == "POST" and request.url.host == httpx.URL(primary).host:
            raise httpx.ConnectError("offline", request=request)
        return _success(request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            llm = _llm(http, primary, fallback_base_url=fallback)
            with count_requests(callback):
                assert (await llm.reflect_low_thinking(HISTORY)).content == "ok"

    asyncio.run(run())
    assert callback.call_args_list == expected


def test_turns_isolate_shared_pool_and_spawned_tasks_keep_their_totals():
    first, second = Mock(), Mock()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_success)) as http:
            llm = _llm(http, dialect="deepseek")
            other = llm.for_session("other")
            with count_requests(first):
                prefill = asyncio.create_task(llm.prefill_cache(HISTORY))
                with count_requests(second):
                    reflection = asyncio.create_task(other.reflect_low_thinking(TEXT))
                followup = asyncio.create_task(llm.reflect_low_thinking(TEXT))
            await asyncio.gather(prefill, reflection, followup)
            await other.reflect_low_thinking(HISTORY)

    asyncio.run(run())
    # Two concurrent prefill templates and one text request, in any order.
    assert [c.args[0] for c in first.call_args_list] == [1, 2, 3]
    assert first.call_args == call(3, 6)
    second.assert_called_once_with(1, 0)


def test_local_addresses_excluded_without_suppressing_lan_or_lookalikes():
    callback = Mock()

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(_success)) as http:
            with count_requests(callback):
                for host in ("LOCALHOST.", "127.0.0.2", "[::1]", "[::ffff:127.0.0.1]", "0.0.0.0", "[::]"):
                    await _llm(http, f"http://{host}:8000/v1").reflect_low_thinking(HISTORY)
                callback.assert_not_called()
                for host in ("localhost.example", "192.168.1.10"):
                    await _llm(http, f"http://{host}:8000/v1").reflect_low_thinking(TEXT)

    asyncio.run(run())
    assert callback.call_args_list == [call(1, 0), call(2, 0)]


def test_cancellation_during_probe_vs_during_model_dispatch():
    callback = Mock()

    def handler(request):
        raise asyncio.CancelledError

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            with count_requests(callback):
                with pytest.raises(asyncio.CancelledError):
                    await _llm(http).reflect_low_thinking(HISTORY)
                callback.assert_not_called()
                # This endpoint skips the dedup probe and goes straight to POST.
                with pytest.raises(asyncio.CancelledError):
                    await _llm(http, "https://api.deepseek.com/v1").reflect_low_thinking(HISTORY)

    asyncio.run(run())
    callback.assert_called_once_with(1, 3)


def test_unsent_and_unrelated_requests_do_not_count():
    callback = Mock()

    async def run():
        with count_requests(callback):
            async with httpx.AsyncClient(transport=httpx.MockTransport(_success)) as http:
                llm = _llm(http)
                await llm.detect_max_model_len()
                await http.post(REMOTE + "/audio/transcriptions", json={"stream": False})
                llm.build_fast_action_payload(HISTORY)
                await llm.stream_fast_action(HISTORY).aclose()
                with pytest.raises(TypeError):
                    await llm.reflect_low_thinking([{"role": "user", "content": object()}])
            with pytest.raises(RuntimeError, match="closed"):
                await llm.reflect_low_thinking(HISTORY)

    asyncio.run(run())
    callback.assert_not_called()
