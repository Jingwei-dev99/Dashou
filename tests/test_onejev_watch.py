import asyncio
import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig, load_config
from skydive_agent.types import ScreenFrame


@asynccontextmanager
async def session(tmp_path, port=8791):
    cfg = AppConfig(agent=AgentConfig(onejev_port=port, proactive_screen_watch=True, watch_min_interval_s=0),
                    vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    base = SkyDiveRuntime(cfg, llm=object(), asr=MockASR())
    app = SkydiveAppSession(AsyncMock(), base)
    app.runtime.submit_screen_watch = AsyncMock()
    try:
        yield app
    finally:
        app._cancel_onejev()
        if app._onejev_task:
            await asyncio.gather(app._onejev_task, return_exceptions=True)
        if app._onejev:
            await app._onejev.aclose()
        await app.runtime.aclose()
        await base.aclose()


async def send(app, seq=1, ratio=.25):
    frame = ScreenFrame(b"sample", 608, 144, seq=seq)
    await app._maybe_trigger_screen_watch({"seq": seq, "change_ratio": ratio}, frame_override=frame)
    return frame


def test_port_is_opt_in_and_local(monkeypatch):
    monkeypatch.delenv("SKYDIVE_ONEJEV_PORT", raising=False)
    assert load_config().agent.onejev_port == 0
    monkeypatch.setenv("SKYDIVE_ONEJEV_PORT", "8791")
    assert load_config().agent.onejev_port == 8791
    for value in ("65536", "-1", "http://example.com"):
        monkeypatch.setenv("SKYDIVE_ONEJEV_PORT", value)
        with pytest.raises(ValueError):
            load_config()


def test_disabled_and_explicit_watches_keep_upstream_path(tmp_path):
    async def check():
        for port in (0, 8791):
            async with session(tmp_path, port) as app:
                if port:
                    app.runtime._active_watch_items = ["monitor the timer"]
                frame = await send(app)
                assert app._onejev_task is None
                app.runtime.submit_screen_watch.assert_awaited_once_with(frame, change_ratio=.25, wait=False)
    asyncio.run(check())


def test_local_payload_threshold_and_malformed_answers(tmp_path):
    async def check():
        async with session(tmp_path) as app:
            response = MagicMock()
            post = app._onejev._client.post = AsyncMock(return_value=response)
            for failed, approval, images, passed in (
                (.64, .3, 1, False), (.65, .01, 1, True), (.01, .95, 1, True),
                (True, .1, 1, False), (float("nan"), .9, 1, False),
                (2, .1, 1, False), (.95, .9, 0, False),
            ):
                response.json.return_value = {
                    "qev": {"media": {"images": images}},
                    "answers": {"failed": {"noul": failed}, "approval": {"noul": approval}},
                }
                frame = await send(app)
                await app._onejev_task
                assert post.call_args.args == ("http://127.0.0.1:8791/v1/systemone",)
                assert post.call_args.kwargs["json"]["media"] == [{"type": "image", "data": frame.data_url()}]
                assert app.runtime.submit_screen_watch.await_count == int(passed)
                app.runtime.submit_screen_watch.reset_mock()
            post.side_effect = TimeoutError()
            await send(app)
            await app._onejev_task
            app.runtime.submit_screen_watch.assert_not_called()
    asyncio.run(check())


def test_latest_candidate_only_and_no_socket_blocking(tmp_path):
    async def check():
        async with session(tmp_path) as app:
            started, release = asyncio.Event(), asyncio.Event()
            seen = []

            async def slow(frame):
                started.set()
                seen.append(frame.seq)
                await release.wait()
                return .95

            app._onejev.score = slow
            await asyncio.wait_for(send(app), timeout=1)
            await asyncio.wait_for(started.wait(), timeout=1)
            await send(app, 2)
            latest = await send(app, 3)
            release.set()
            await app._onejev_task
            assert seen == [1, 3]
            app.runtime.submit_screen_watch.assert_awaited_once_with(latest, change_ratio=.25, wait=False)
    asyncio.run(check())


@pytest.mark.parametrize("interrupt", ["live.stop", "computer.input.nack", "busy", "asr", "cooldown"])
def test_interrupt_drops_late_result(tmp_path, interrupt):
    async def check():
        async with session(tmp_path) as app:
            started, release = asyncio.Event(), asyncio.Event()

            async def slow(frame):
                started.set()
                await release.wait()
                return 1

            app._onejev.score = slow
            await send(app, ratio=.001)
            assert app._onejev_task is None
            await send(app)
            await asyncio.wait_for(started.wait(), timeout=1)
            if interrupt == "busy":
                app.runtime._state = "running"
            elif interrupt == "asr":
                app._asr_in_flight = 1
            elif interrupt == "cooldown":
                app.runtime.last_action_finished_at = asyncio.get_running_loop().time()
            else:
                await app.handle_json(json.dumps({"type": interrupt, "data": {}}))
            release.set()
            await asyncio.gather(app._onejev_task, return_exceptions=True)
            app.runtime.submit_screen_watch.assert_not_called()
    asyncio.run(check())
