import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.llm.onejev import _INTENTS
from skydive_agent.types import ScreenFrame


def decision(label="vision", confidence=.98, veto=.05, match=.05):
    probs = {key: .001 for key in _INTENTS}
    probs[label] = 1 - (len(probs) - 1) * .001
    return {"qev": {"media": {"images": 0}}, "answers": {
        "route": {"type": "choice", "choice": label, "confidence": confidence, "probabilities": probs},
        "veto": {"type": "noul", "noul": veto},
        "match": {"noul": match},
    }}


class Cloud:
    def __init__(self, turns):
        self.turns = iter(turns)
        self.messages = []
        self.last_ttft_ms = 42
        self.last_usage = {}
        self.reflect_low_thinking = AsyncMock(return_value=LLMCallResult(
            content='{"task_completed":true,"should_continue":false,"next_action_plan":""}'
        ))

    async def stream_fast_action(self, messages):
        self.messages.append(messages)
        yield next(self.turns)


@asynccontextmanager
async def desktop(tmp_path, *turns, enabled=True):
    cfg = AppConfig(agent=AgentConfig(onejev_port=8791, onejev_router=enabled, device_target="macos",
                                      reflect_mode="always"), vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    base = SkyDiveRuntime(cfg, llm=Cloud(turns), asr=MockASR())
    app = SkydiveAppSession(AsyncMock(), base)
    rt = app.runtime
    rt.executor = DryRunExecutor()
    rt._frame_provider = Mock(side_effect=lambda seq: ScreenFrame(b"frame", 640, 480, seq))
    rt._fresh_frame_provider = AsyncMock(side_effect=lambda seq: ScreenFrame(b"fresh", 640, 480, seq))
    response = Mock()
    response.json.return_value = decision()
    app._onejev._client.post = AsyncMock(return_value=response)
    try:
        yield app, rt, app._onejev._client.post
    finally:
        await rt.aclose()
        await app._onejev.aclose()
        await base.aclose()


@pytest.mark.parametrize("phrase,label,verb", [
    ("能报个时吗？", "clock", "say"), ("今儿周几呀？", "date", "say"),
    ("再往下挪一屏。", "pagedown", "press"), ("往下滑。", "pagedown", "press"),
    ("清空画笔。", "clear", "clear"), ("你画的圈可以擦掉了", "clear", "clear"),
])
def test_confirmed_local_command_never_calls_cloud_or_capture(tmp_path, phrase, label, verb):
    async def run():
        async with desktop(tmp_path) as (_, rt, post):
            post.return_value.json.return_value = decision(label)
            result = await rt.submit_text(phrase, source="voice")
            assert result["status"] == "completed"
            assert [c.verb for c in rt.executor.executed] == [verb]
            if verb == "press":
                assert rt.executor.executed[0].args == {"keys": ["pagedown"]}
            post.assert_awaited_once()
            payload = post.await_args.kwargs["json"]
            assert "media" not in payload and payload["state"] == {"utterance": phrase}
            assert payload["questions"]["route"]["type"] == "choice"
            assert set(payload["questions"]["route"]["criteria"]) == set(_INTENTS)
            assert not rt.llm.messages
            rt.llm.reflect_low_thinking.assert_not_awaited()
            rt._frame_provider.assert_not_called()
    asyncio.run(run())


def test_text_is_isolated_from_screen_memory_and_cannot_execute(tmp_path):
    async def run():
        answer = "click 100 200\npress enter"
        async with desktop(tmp_path, answer) as (_, rt, post):
            post.return_value.json.return_value = decision("text")
            rt.memory.append_user("old text", frame=ScreenFrame(b"old", 640, 480))
            rt.memory.append_assistant("done")
            goal = "解释一下什么是缓存"
            result = await rt.submit_text(goal)
            assert result["status"] == "completed"
            assert [cmd.verb for cmd in rt.executor.executed] == ["say"]
            assert rt.executor.executed[0].args["text"] == answer
            messages, = rt.llm.messages
            assert len(messages) == 2 and messages[-1] == {"role": "user", "content": goal}
            assert "old text" not in str(messages) and "image_url" not in str(messages)
            assert post.await_count == 1 and not rt._initial_frame_recorded
            rt.llm.reflect_low_thinking.assert_not_awaited()
            rt._frame_provider.assert_not_called()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["low", "nan", "invalid", "timeout", "disabled", "active_watch",
                                  "veto", "unknown", "mismatch", "bad_veto"])
def test_uncertain_direct_requests_keep_visual_path_and_verification(tmp_path, case):
    async def run():
        async with desktop(tmp_path, 'say "ok"\ndone\n', enabled=case != "disabled") as (_, rt, post):
            if case == "active_watch":
                rt._active_watch_items = ["watch timer"]
            elif case == "timeout":
                post.side_effect = TimeoutError()
            elif case == "invalid":
                post.return_value.json.return_value = {"wrong": True}
            elif case == "veto":
                post.return_value.json.return_value = decision("pagedown", veto=.75)
            elif case == "bad_veto":
                post.return_value.json.return_value = decision("pagedown", veto=False)
            elif case == "unknown":
                post.return_value.json.return_value = decision("press enter")
            elif case == "mismatch":
                post.return_value.json.return_value["answers"]["route"]["choice"] = "pagedown"
            else:
                post.return_value.json.return_value = decision("pagedown", confidence=float("nan") if case == "nan" else .89)
            result = await rt.submit_text("往下滑。")
            assert result["status"] == "completed"
            assert not any(cmd.verb == "press" for cmd in rt.executor.executed)
            assert "image_url" in str(rt.llm.messages[0])
            rt.llm.reflect_low_thinking.assert_awaited_once()
            if case in ("disabled", "active_watch"):
                post.assert_not_awaited()
    asyncio.run(run())


@pytest.mark.parametrize("done", ["done", 'done "answered"'])
def test_only_completed_read_only_visual_reply_can_skip_verification(tmp_path, done):
    async def run():
        async with desktop(tmp_path, f'say "99元"\n{done}\n', 'click 10 20\ndone "clicked"\n') as (_, rt, post):
            post.return_value.json.return_value = decision(match=.98)
            assert (await rt.submit_text("页面上多少钱？"))["status"] == "completed"
            assert "image_url" in str(rt.llm.messages[0])
            rt.llm.reflect_low_thinking.assert_not_awaited()
            assert post.await_args.kwargs["json"]["state"]["answer"] == "99元"
            assert (await rt.submit_text("点击个人。"))["status"] == "completed"
            rt.llm.reflect_low_thinking.assert_awaited_once()
            assert post.await_count == 3
    asyncio.run(run())


def test_same_model_questions_for_all_phrasings_and_no_unsupported_actions(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt, post):
            for text, label in (("不要往下滑", "deny"), ("往下滑看具体的详情。", "complex"),
                                ("点击个人", "other"), ("解释一下这个页面", "vision")):
                post.return_value.json.return_value = decision(label)
                assert await rt.router.route(text, target="macos") == "vision"
            assert post.await_count == 4
            assert all(c.kwargs["json"]["questions"] == post.await_args.kwargs["json"]["questions"]
                       for c in post.await_args_list)
            post.return_value.json.return_value = decision("pagedown")
            assert await rt.router.route("把页面向下滚一页", target="android") == "vision"
            assert not await rt.router.ready_for_partial("看看屏幕上的", target="macos")
            assert not await rt.router.answer_complete("先解释一下再帮我点击确定？", "已回答")
            rt.cfg.llm.dialect = "openai_realtime"
            await app.notify_config_updated()
            assert rt.router is None
    asyncio.run(run())


def test_jev_never_runs_legacy_shortcuts_even_on_partial_speech(tmp_path, monkeypatch):
    matcher = Mock(side_effect=AssertionError("legacy matcher called"))
    for module in ("skydive_agent.api.skydive_session", "skydive_agent.agent.runtime"):
        for name in ("match_instant_request", "match_instant_partial_prep"):
            monkeypatch.setattr(f"{module}.{name}", matcher)
    monkeypatch.setattr("skydive_agent.api.skydive_session.match_instant_clear", matcher)

    async def run():
        async with desktop(tmp_path) as (app, rt, post):
            rt.vad = Mock(in_speech=True)
            rt.asr.text = "帮我打开浏览器"
            app._spawn_partial_asr_job(b"audio", app._utterance_gen)
            await app._partial_asr_task
            assert not rt.executor.executed and not app._early_dispatch_tasks
            post.assert_awaited_once()
            app._has_emitted_ink = True
            app.latest_app_frame = ScreenFrame(b"test", 640, 480)
            post.return_value.json.return_value = decision("clear")
            await app._start_task("清空画笔", source="voice")
            assert (await rt._active_task)["status"] == "completed"
            assert [cmd.verb for cmd in rt.executor.executed] == ["clear"]
            assert post.await_count == 2
            matcher.assert_not_called()
    asyncio.run(run())


def test_partial_deferred_on_uncertainty_and_never_clicks(tmp_path):
    async def run():
        async with desktop(tmp_path, "click 10 20\n") as (app, rt, post):
            rt.vad = Mock(in_speech=True)
            rt.asr.text = "帮我看看屏幕上的价格"
            post.side_effect = TimeoutError()
            app._spawn_partial_asr_job(b"audio", app._utterance_gen)
            await app._partial_asr_task
            post.assert_awaited_once()
            assert not rt.llm.messages and not app._early_dispatch_tasks
            post.side_effect = None
            post.return_value.json.return_value = decision(match=.98)
            rt.asr.text += "到底是多少"
            app._spawn_partial_asr_job(b"audio", app._utterance_gen)
            await app._partial_asr_task
            await asyncio.gather(*app._early_dispatch_tasks)
            assert (await rt._active_task)["status"] == "early_noop"
            assert len(rt.llm.messages) == 1 and not rt.executor.executed
    asyncio.run(run())


def test_new_input_cancels_pending_route(tmp_path):
    async def run():
        async with desktop(tmp_path) as (_, rt, post):
            entered = asyncio.Event()

            async def pending(*args, **kwargs):
                entered.set()
                await asyncio.Event().wait()

            post.side_effect = pending
            await rt.submit_text("现在几点了", source="voice", wait=False)
            await asyncio.wait_for(entered.wait(), 1)
            post.side_effect = None
            post.return_value.json.return_value = decision("pageup")
            assert (await rt.submit_text("往上滑。"))["status"] == "completed"
            assert post.await_count == 2
            assert [cmd.raw for cmd in rt.executor.executed] == ["press pageup"]
            assert not rt.llm.messages
    asyncio.run(run())
