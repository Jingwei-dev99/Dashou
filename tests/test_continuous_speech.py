import asyncio
from unittest.mock import AsyncMock

import pytest

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession, speech_endpoint_ms
from skydive_agent.audio.asr import ASREvent, MockASR, QWEN_NAME
from skydive_agent.audio.vad import SileroVAD
from skydive_agent.config import AppConfig, VADConfig
from skydive_agent.llm.onejev import Decision, Relation, Route


def detector():
    cfg = VADConfig(start_ms=64, hangover_ms=512, pre_roll_ms=192,
                    silero_release_threshold=.35, adaptive_endpoint=True, streaming_partial=False)
    return SileroVAD(cfg, prob_fn=lambda pcm: pcm[0] / 100)


def samples(score, windows, rate=16000):
    return bytes((score, 0)) * (rate * 32 // 1000) * windows


def test_weak_initial_and_final_syllables_preserved_without_triggering_on_noise():
    vad = detector()
    assert not vad.feed(samples(40, 15))
    start, = vad.feed(samples(95, 2))
    assert start.pcm == samples(40, 6) + samples(95, 2)
    assert all(e.kind == "speech_chunk" for e in vad.feed(samples(40, 18)))
    assert vad.in_speech
    pause, end = [e for e in vad.feed(samples(0, 16)) if e.kind != "speech_chunk"]
    assert pause.kind == "speech_pause" and end.kind == "speech_end"
    assert pause.pause_id == end.pause_id != 0
    assert not vad.in_speech
    assert not vad.set_pause_endpoint(pause.pause_id, 320)


@pytest.mark.parametrize("text,ms", [
    ("往下滑。", 320), ("查看最近的包年的。", 864), ("不要。", 864),
    ("请帮我把", 864), ("点击企业。", 512), ("往下滑看详情。", 512),
    ("不有。", 864), ("吴耀。", 864), ("取消。", 320), ("停止。", 320),
])
def test_pause_policy(text, ms):
    assert speech_endpoint_ms(text, 512, target="macos") == ms


def test_resume_invalidates_previous_pause_even_in_same_packet():
    vad = detector()
    events = vad.feed(samples(95, 8) + samples(0, 13) + samples(95, 8) + samples(0, 6))
    first, second = [e for e in events if e.kind == "speech_pause"]
    assert not vad.set_pause_endpoint(first.pause_id, 320)
    assert vad.set_pause_endpoint(second.pause_id, 864)
    assert not any(e.kind == "speech_end" for e in vad.feed(samples(0, 20)))
    end, = vad.feed(samples(0, 1))
    assert end.kind == "speech_end" and end.pause_id == second.pause_id
    assert end.pcm.count(samples(95, 8)) == 2


def session(tmp_path):
    cfg = AppConfig(vad=VADConfig(backend="energy"))
    cfg.context.runs_dir = str(tmp_path)
    base = SkyDiveRuntime(cfg, llm=object(), asr=MockASR())
    app = SkydiveAppSession(AsyncMock(), base)
    app.runtime.vad = detector()
    app.runtime.cfg.agent.device_target = "macos"
    app.runtime.asr.name = QWEN_NAME
    app.emit = AsyncMock()
    app._start_task = AsyncMock()
    return app


async def feed(app, score, windows):
    await app.handle_binary(MEDIA_HEADER.pack(2, 0., 1) + samples(score, windows, 24000))


@pytest.mark.parametrize("fragment", ["不要。", "不有。"])
def test_live_chinese_pause_joins_negation_and_reuses_only_latest_decode(tmp_path, fragment):
    async def run():
        app = session(tmp_path)
        asr = app.runtime.asr
        asr.text = fragment
        await feed(app, 95, 10)
        await feed(app, 0, 6)
        await app._partial_asr_task
        await feed(app, 0, 15)  # 672 ms in total; still waiting for the object
        app._start_task.assert_not_awaited()
        assert app.runtime.vad.in_speech
        asr.text = "不要删除这个文件。"
        await feed(app, 95, 20)
        await feed(app, 0, 6)
        await app._partial_asr_task
        await feed(app, 0, 10)
        await asyncio.gather(*app._asr_tasks)
        app._start_task.assert_awaited_once_with(asr.text, source="voice")
        assert asr.calls == 2
        finals = [c.kwargs["text"] for c in app.emit.await_args_list
                  if c.args[0] == "live.transcript" and c.kwargs["final"]]
        assert finals == [asr.text]
    asyncio.run(run())


def test_short_commands_stay_separate_without_duplicate_decodes(tmp_path):
    async def run():
        app = session(tmp_path)
        for phrase in ["往下滑。", "再往下滑。"]:
            app.runtime.asr.text = phrase
            await feed(app, 95, 10)
            await feed(app, 0, 6)
            await app._partial_asr_task
            await feed(app, 0, 4)
            await asyncio.gather(*app._asr_tasks)
        assert app.runtime.asr.calls == 2
        assert [c.args[0] for c in app._start_task.await_args_list] == ["往下滑。", "再往下滑。"]
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["remote", "failure", "stop"])
def test_pause_preview_never_adds_remote_calls_and_can_be_discarded(tmp_path, mode):
    async def run():
        app = session(tmp_path)
        asr = app.runtime.asr
        asr.transcribe = AsyncMock(return_value=ASREvent("点击个人。"))
        if mode == "remote":
            asr.name = "http:test"
        elif mode == "failure":
            asr.transcribe.side_effect = [TimeoutError(), ASREvent("点击个人。")]
        await feed(app, 95, 10)
        await feed(app, 0, 6)
        if mode == "remote":
            assert app._partial_asr_task is None
        else:
            await app._partial_asr_task
        app._start_task.assert_not_awaited()
        if mode == "stop":
            app._discard_pending_speech()
            assert app._pause_result is None
        await feed(app, 0, 10)
        await asyncio.gather(*app._asr_tasks)
        assert asr.transcribe.await_count == (2 if mode == "failure" else 1)
        assert app._start_task.await_count == int(mode != "stop")
    asyncio.run(run())


def test_cached_final_cannot_overtake_slow_final(tmp_path):
    async def run():
        app = session(tmp_path)
        release = asyncio.Event()

        async def slow(*_):
            await release.wait()
            return ASREvent("第一句")

        app.runtime.asr.transcribe = slow
        app._spawn_asr_job(b"first")
        app._spawn_asr_job(b"second", cached=ASREvent("第二句"))
        await asyncio.sleep(0)
        app._start_task.assert_not_awaited()
        release.set()
        await asyncio.gather(*app._asr_tasks)
        assert [c.args[0] for c in app._start_task.await_args_list] == ["第一句", "第二句"]
    asyncio.run(run())


@pytest.mark.parametrize("still_running", [False, True])
def test_pause_decision_transfers_once_to_final_without_early_action(tmp_path, still_running):
    async def run():
        app = session(tmp_path)
        rt = app.runtime
        rt.cfg.agent.interaction_mode = "enforce"
        rt.cfg.agent.interaction_preview = rt.cfg.agent.interaction_endpoint = True
        rt.router = AsyncMock()
        entered, release = asyncio.Event(), asyncio.Event()

        async def decide(*args, **kwargs):
            entered.set()
            await release.wait()
            return Decision(Relation.NEW_TASK, Route.CLOCK)

        rt.router.decide.side_effect = decide
        rt.asr.text = "现在几点了？"
        await feed(app, 95, 10)
        await feed(app, 0, 6)
        await asyncio.wait_for(entered.wait(), 1)
        if not still_running:
            release.set()
            await app._partial_asr_task
        app._start_task.assert_not_awaited()
        await feed(app, 0, 10 if still_running else 6)
        assert not rt.vad.in_speech
        release.set()
        await asyncio.gather(*app._asr_tasks)
        app._start_task.assert_awaited_once_with(rt.asr.text, source="voice", route_override=Route.CLOCK)
        rt.router.decide.assert_awaited_once()
        assert rt.asr.calls == 1
    asyncio.run(run())


def test_new_audio_invalidates_preview_and_keeps_negation(tmp_path):
    async def run():
        app = session(tmp_path)
        rt = app.runtime
        rt.cfg.agent.interaction_mode = "enforce"
        rt.cfg.agent.interaction_preview = rt.cfg.agent.interaction_browser = True
        rt.router = AsyncMock()
        rt.router.decide.side_effect = [
            Decision(Relation.NEW_TASK, Route.BROWSER), Decision(Relation.UNCERTAIN)
        ]
        rt.asr.text = "打开浏览器"
        await feed(app, 95, 10)
        await feed(app, 0, 6)
        await app._partial_asr_task
        rt.asr.text = "打开浏览器，不，先别打开。"
        await feed(app, 95, 10)
        await feed(app, 0, 6)
        await app._partial_asr_task
        await feed(app, 0, 10)
        await asyncio.gather(*app._asr_tasks)
        assert rt.router.decide.await_count == 2 and not app.interaction.held
        app._start_task.assert_not_awaited()
    asyncio.run(run())
