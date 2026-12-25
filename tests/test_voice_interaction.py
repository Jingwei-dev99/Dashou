import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent import config
from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import SkydiveAppSession
from skydive_agent.audio.asr import ASREvent, MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.llm.onejev import Decision, Relation, Route
from skydive_agent.types import ActionCommand, ScreenFrame


class Model:
    last_ttft_ms = 0
    last_usage = {}

    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = []

    async def stream_fast_action(self, messages):
        self.calls.append(messages)
        self.started.set()
        await self.release.wait()
        yield "click 20 20\ndone\n"


@asynccontextmanager
async def desktop(tmp_path, mode="enforce"):
    cfg = AppConfig(agent=AgentConfig(device_target="macos", interaction_mode=mode, interaction_browser=True,
                                      onejev_port=8791, max_steps_per_task=1),
                    vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    base = SkyDiveRuntime(cfg, llm=Model(), asr=MockASR())
    session = SkydiveAppSession(AsyncMock(), base)
    session.emit = AsyncMock()
    session._frame_ready.set()
    rt = session.runtime
    rt.executor = DryRunExecutor()
    rt._frame_provider = Mock(side_effect=lambda seq: ScreenFrame(b"image", 640, 480, seq))
    rt.router.decide = AsyncMock()
    rt.router.route = AsyncMock(return_value=Route.VISION)
    try:
        yield session, rt
    finally:
        session._discard_pending_speech()
        await rt.aclose()
        await session.interaction.close()
        await session._onejev.aclose()
        await base.aclose()


async def speak(app, decision, text="一段模拟对话", **kwargs):
    app.runtime.router.decide.return_value = decision
    app._spawn_asr_job(b"", cached=ASREvent(text), **kwargs)
    await asyncio.wait_for(asyncio.gather(*app._asr_tasks), 2)
    return [c.kwargs for c in app.emit.await_args_list if c.args[0] == "interaction.decision"][-1]


async def working(app):
    await app._start_task("查找资料", source="text")
    await asyncio.wait_for(app.runtime.llm.started.wait(), 1)
    return app._active_task_id


def test_jev_normal_launch_uses_one_decision_before_dispatch(monkeypatch, tmp_path):
    monkeypatch.setattr(config.sys, "platform", "darwin")
    monkeypatch.setattr(config, "_load_local_env", lambda path: None)
    monkeypatch.setenv("SKYDIVE_JEV_EDITION", "1")
    monkeypatch.setenv("SKYDIVE_ONEJEV_PORT", "8791")
    monkeypatch.delenv("SKYDIVE_INTERACTION_MODE", raising=False)
    path = Path(__file__).resolve().parents[1] / "config.toml"
    agent = config.load_config(path).agent
    assert agent.interaction_mode == config.load_config().agent.interaction_mode == "enforce"
    assert agent.onejev_router and not agent.instant_shortcuts

    async def run():
        async with desktop(tmp_path, mode=agent.interaction_mode) as (app, rt):
            result = await speak(app, Decision(Relation.UNCERTAIN, reason="blocked"))
            assert result["outcome"] == "ignored" and not app._tasks
            assert not rt.llm.calls and not rt._frame_provider.called
            rt.router.decide.assert_awaited_once()
            rt.router.route.assert_not_awaited()
    asyncio.run(run())
    monkeypatch.setenv("SKYDIVE_INTERACTION_MODE", "shadow")
    assert config.load_config(path).agent.interaction_mode == "shadow"


@pytest.mark.parametrize("route,verb", [(Route.BROWSER, "default_browser"), (Route.DATE, "say"),
                                       (Route.PAGE_DOWN, "press"), (Route.CLEAR, "clear")])
def test_no_second_routing_or_screen_for_local_request(tmp_path, route, verb):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            result = await speak(app, Decision(Relation.NEW_TASK, route), ptt=True)
            assert result["outcome"] == "started"
            await asyncio.wait_for(rt._active_task, 1)
            assert [cmd.verb for cmd in rt.executor.executed] == [verb]
            rt.router.route.assert_not_awaited()
            assert rt.router.decide.await_args.kwargs["ptt"]
            assert not rt.llm.calls and not rt._frame_provider.called
    asyncio.run(run())


def test_ignore_preserves_task_and_does_not_log_transcript(tmp_path, capsys):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            tid = await working(app)
            old = rt._active_task
            result = await speak(app, Decision(Relation.IGNORE), "不应该出现在日志的内容")
            assert result["outcome"] == "ignored"
            assert app._active_task_id == tid and rt._active_task is old and not old.done()
            assert rt._resume_event.is_set()
            assert "不应该出现在日志" not in str(rt.memory.messages()) + str(app.emit.await_args_list)
            assert rt.router.decide.await_args.kwargs["goal"] == "查找资料"
    asyncio.run(run())
    assert "不应该出现在日志" not in capsys.readouterr().out


@pytest.mark.parametrize("relation", [Relation.CONTINUE, Relation.CORRECT])
def test_revision_retains_task_and_invalidates_old_worker(tmp_path, relation):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            tid = await working(app)
            old, version = rt._active_task, rt.revision
            result = await speak(app, Decision(relation), "最近一个月")
            assert result["outcome"] == "updated" and old.cancelled()
            assert result["route"] == "vision"
            assert app._active_task_id == tid and rt.revision > version
            assert "最近一个月" in rt._current_goal and "查找资料" in rt._current_goal
            assert rt._resume_event.is_set() and not rt.executor.executed
            assert not any(c.args[0] == "task.outcome" for c in app.emit.await_args_list)
    asyncio.run(run())


@pytest.mark.parametrize("relation", [Relation.CONTINUE, Relation.CORRECT])
def test_text_followup_never_promotes_to_vision_or_reroutes(tmp_path, relation):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            await speak(app, Decision(Relation.NEW_TASK, Route.TEXT), "解释递归")
            await asyncio.wait_for(rt.llm.started.wait(), 1)
            rt.llm.started.clear()
            result = await speak(app, Decision(relation), "用一句话")
            await asyncio.wait_for(rt.llm.started.wait(), 1)
            assert result["outcome"] == "updated" and result["route"] == "text"
            assert rt.router.decide.await_count == 2
            rt.router.route.assert_not_awaited()
            assert not rt._frame_provider.called and not rt.executor.executed
            assert len(rt.llm.calls) == 2
            prompt = rt.llm.calls[-1][-1]["content"]
            assert "解释递归" in prompt and "用一句话" in prompt and "当前界面" not in prompt
    asyncio.run(run())


def test_local_followup_never_replays_or_promotes_to_cloud(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            rt.router.decide.side_effect = [
                Decision(Relation.NEW_TASK, Route.BROWSER), Decision(Relation.CORRECT),
            ]
            app._spawn_asr_job(b"", cached=ASREvent("打开浏览器"))
            app._spawn_asr_job(b"", cached=ASREvent("我说错了"))
            await asyncio.wait_for(asyncio.gather(*app._asr_tasks), 1)
            assert app.interaction.held and not rt._resume_event.is_set()
            assert not rt.llm.calls and not rt.executor.executed and not rt._frame_provider.called
            rt.router.route.assert_not_awaited()
    asyncio.run(run())


def test_uncertainty_listens_for_next_voice_without_accepting_manual_responses(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            app.live_on = True
            tid = await working(app)
            rt.router.decide.side_effect = TimeoutError
            result = await speak(app, None)
            assert result["outcome"] == "paused" and not rt._resume_event.is_set()
            assert app.status_label == "Listening" and not app.status_detail
            assert app._active_task_id == tid
            rt.llm.release.set()
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            assert not rt.executor.executed
            for old_event in ("interaction.resume", "interaction.cancel"):
                await app.handle_json(json.dumps({"type": old_event, "data": {}}))
                assert app.interaction.held and not rt._resume_event.is_set()
                assert app._active_task_id == tid and not rt.is_idle
            rt.router.decide.side_effect = None
            await speak(app, Decision(Relation.IGNORE))
            assert app.interaction.held and not rt._resume_event.is_set()
            result = await speak(app, Decision(Relation.CANCEL))
            assert result["outcome"] == "cancelled" and rt.is_idle
            assert not rt.executor.executed and not app.interaction.held
    asyncio.run(run())


def test_voice_correction_after_uncertainty_replans_without_click(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            tid = await working(app)
            old = rt._active_task
            await speak(app, Decision(Relation.UNCERTAIN, reason="blocked"))
            result = await speak(app, Decision(Relation.CORRECT), "改成只查本周的")
            assert result["outcome"] == "updated" and old.cancelled()
            assert app._active_task_id == tid and rt._resume_event.is_set()
            assert not app.interaction.held and not rt.executor.executed
    asyncio.run(run())


def test_esc_while_classifying_cannot_reactivate_task(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            await working(app)
            entered = asyncio.Event()

            async def slow(*args, **kwargs):
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    return Decision(Relation.NEW_TASK, Route.BROWSER)

            rt.router.decide.side_effect = slow
            app._spawn_asr_job(b"", cached=ASREvent("打开浏览器"))
            jobs = list(app._asr_tasks)
            await asyncio.wait_for(entered.wait(), 1)
            await app._handle_global_esc(False)
            await asyncio.gather(*jobs, return_exceptions=True)
            assert rt.is_idle and not rt.executor.executed and app._active_task_id is None
    asyncio.run(run())


def test_cancellation_no_cloud_and_no_resume_of_old_click(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            await working(app)
            old = rt._active_task
            result = await speak(app, Decision(Relation.CANCEL))
            rt.llm.release.set()
            await asyncio.sleep(0)
            assert old.cancelled() and rt.is_idle and result["outcome"] == "cancelled"
            assert len(rt.llm.calls) == 1 and not rt.executor.executed
    asyncio.run(run())


def test_shadow_observes_without_replacing_legacy_dispatch(tmp_path):
    async def run():
        async with desktop(tmp_path, mode="shadow") as (app, rt):
            result = await speak(app, Decision(Relation.IGNORE))
            assert result["outcome"] == "observed"
            await asyncio.wait_for(rt.llm.started.wait(), 1)
            rt.router.route.assert_awaited_once()
    asyncio.run(run())


def test_preview_reuse_and_stale_revision(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            rt.router.decide.return_value = Decision(Relation.IGNORE)
            candidate = await app.interaction.classify("第一句")
            prediction = asyncio.create_task(asyncio.sleep(0, result=candidate))
            result = await speak(app, None, "第一句", prediction=prediction)
            assert result["reused"] and rt.router.decide.await_count == 1
            await working(app)
            prediction = asyncio.create_task(asyncio.sleep(0, result=candidate))
            result = await speak(app, Decision(Relation.CANCEL), "第一句", prediction=prediction)
            assert not result["reused"] and rt.router.decide.await_count == 2
            assert rt.is_idle
    asyncio.run(run())


def test_partial_audio_does_not_enter_active_task(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            await working(app)
            rt.vad._in_speech = True
            rt.asr.text = "这段不该发送给外部模型"
            app._spawn_partial_asr_job(b"pcm", app._utterance_gen)
            await app._partial_asr_task
            assert not rt._live_stream_notes and not rt.router.decide.called
    asyncio.run(run())


def test_block_browser_when_disabled_or_drive_consent_revoked(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            rt.cfg.agent.interaction_browser = False
            assert (await speak(app, Decision(Relation.NEW_TASK, Route.BROWSER)))["outcome"] == "ignored"
            assert not rt.llm.calls and rt.is_idle
            rt.cfg.agent.interaction_browser = True
            app.mode = "drive"
            app.drive_consent = False
            app._wire_executor._local_macos.execute = AsyncMock()
            result = await app._wire_executor.execute(ActionCommand("default_browser", {}, "default_browser"), None)
            assert not result.ok
            app._wire_executor._local_macos.execute.assert_not_awaited()
    asyncio.run(run())


def test_paused_task_does_not_resume_after_frame_change(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            await working(app)
            app.latest_app_frame = ScreenFrame(b"before", 640, 480)
            app.interaction.pause()
            app.latest_app_frame = ScreenFrame(b"after", 800, 480)
            result = await speak(app, Decision(Relation.IGNORE))
            assert result["outcome"] == "paused"
            assert not rt._resume_event.is_set()
            assert app.interaction.held
    asyncio.run(run())


def test_waiting_for_action_ack_does_not_launch_duplicate_plan(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            tid = await working(app)
            entered = asyncio.Event()

            async def pending(*args):
                entered.set()
                await asyncio.Event().wait()

            rt.executor.execute = AsyncMock(side_effect=pending)
            rt.llm.release.set()
            await asyncio.wait_for(entered.wait(), 1)
            assert rt.pending_action_id is not None
            result = await speak(app, Decision(Relation.CORRECT))
            assert result["outcome"] == "paused" and tid == app._active_task_id
            assert len(rt.llm.calls) == 1
            rt.executor.execute.assert_awaited_once()
            await app._handle_global_esc(False)
            assert rt.pending_action_id is None
    asyncio.run(run())


@pytest.mark.parametrize("route", [Route.BROWSER, Route.VISION])
def test_cancel_from_second_sentence_before_first_action(tmp_path, route):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            rt.router.decide.side_effect = [
                Decision(Relation.NEW_TASK, route), Decision(Relation.CANCEL),
            ]
            app._spawn_asr_job(b"", cached=ASREvent("打开浏览器"))
            app._spawn_asr_job(b"", cached=ASREvent("不对，取消"))
            await asyncio.wait_for(asyncio.gather(*app._asr_tasks), 1)
            assert rt.is_idle and not rt.executor.executed
            assert not rt.llm.calls and not rt._frame_provider.called
            assert rt.router.decide.await_args.kwargs["goal"] == "打开浏览器"
    asyncio.run(run())


def test_no_proactive_dispatch_while_held(tmp_path):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            await working(app)
            await speak(app, Decision(Relation.UNCERTAIN))
            assert app.interaction.held and not rt._resume_event.is_set()
            frame = ScreenFrame(b"image", 640, 480)
            assert (await rt.submit_screen_watch(frame))["status"] == "skipped"
            assert len(rt.llm.calls) == 1
    asyncio.run(run())


@pytest.mark.parametrize("reason", ["blocked", "empty", "timeout"])
def test_idle_rejection_listens_and_accepts_next_voice_automatically(tmp_path, reason):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            app.live_on = True
            if reason == "blocked":
                await speak(app, Decision(Relation.UNCERTAIN, reason=reason))
            else:
                rt.asr.transcribe = AsyncMock(return_value=ASREvent(""), side_effect=TimeoutError if reason == "timeout" else None)
                app._spawn_asr_job(b"")
                await asyncio.gather(*app._asr_tasks)
            decisions = [c.kwargs for c in app.emit.await_args_list if c.args[0] == "interaction.decision"]
            assert decisions[-1]["outcome"] == "ignored"
            assert app.status_label == "Listening" and not app.status_detail
            assert not app.interaction.held and rt.is_idle and rt._resume_event.is_set()
            assert not rt.llm.calls and not rt.executor.executed and not rt._frame_provider.called
            result = await speak(app, Decision(Relation.NEW_TASK, Route.CLOCK), "现在几点")
            assert result["outcome"] == "started"
            await asyncio.wait_for(rt._active_task, 1)
            assert [cmd.verb for cmd in rt.executor.executed] == ["say"]
    asyncio.run(run())


@pytest.mark.parametrize("fail", [False, True])
def test_unusable_voice_never_resumes_an_old_action_or_replaces_task(tmp_path, fail):
    async def run():
        async with desktop(tmp_path) as (app, rt):
            tid = await working(app)
            rt.asr.transcribe = AsyncMock(return_value=ASREvent(""), side_effect=TimeoutError if fail else None)
            app._spawn_asr_job(b"")
            await asyncio.gather(*app._asr_tasks)
            assert app.interaction.held and not rt._resume_event.is_set()
            assert tid == app._active_task_id
            rt.router.decide.assert_not_awaited()
            decisions = [c.kwargs for c in app.emit.await_args_list if c.args[0] == "interaction.decision"]
            assert decisions[-1]["outcome"] == "paused"
    asyncio.run(run())
