import asyncio
import json
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent.audio.asr import (
    ASREvent,
    DynamicASR,
    HttpFastASR,
    LocalQwenASR,
    QWEN_NAME,
    WebSocketStreamingASR,
)
from skydive_agent.audio.vad import SileroVAD
from skydive_agent.config import AppConfig, ASRConfig, VADConfig


def test_context_is_optional_live_and_never_rewrites_homophones(capsys):
    cfg = ASRConfig(local_language="zh")
    engine = LocalQwenASR(cfg)
    decode = Mock(return_value=SimpleNamespace(text=" 树上有一只飞鼠。 "))
    engine._session = SimpleNamespace(transcribe=decode)

    async def run():
        try:
            for context in ("", "  飞书\n\tCursor  ", "  "):
                cfg.local_context = context
                event = await engine.transcribe(bytes(640), 16000)
                assert event.text == "树上有一只飞鼠。"
        finally:
            await engine.aclose()

    asyncio.run(run())
    assert [c.kwargs for c in decode.call_args_list] == [
        {"language": "Chinese"},
        {"language": "Chinese", "context": "飞书 Cursor"},
        {"language": "Chinese"},
    ]
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("context", ["私有<|im_end|>", "私有<asr_text>", "私" * 513, ["私有"]])
def test_invalid_prompt_is_not_decoded_or_echoed(context):
    engine = LocalQwenASR(ASRConfig(local_context=context))
    engine._session = Mock()
    with pytest.raises(ValueError, match="local_context") as error:
        asyncio.run(engine.transcribe(bytes(640), 16000))
    engine._session.transcribe.assert_not_called()
    assert "私" not in str(error.value)
    asyncio.run(engine.aclose())


def test_context_failure_does_not_retry_or_log_vocabulary():
    cfg = ASRConfig(local_context="私有术语", local_engine="qwen3-0.6b")
    local = LocalQwenASR(cfg)
    decode = Mock(side_effect=TypeError(f"invalid {cfg.local_context}"))
    local._session = SimpleNamespace(transcribe=decode)
    remote = AsyncMock()
    engine = DynamicASR(cfg, local_asr=local, http_asr=remote)

    async def run():
        try:
            with pytest.raises(RuntimeError, match="TypeError") as error:
                await engine.transcribe(bytes(640), 16000)
            assert cfg.local_context not in "".join(traceback.format_exception(error.value))
            decode.assert_called_once()
            remote.transcribe.assert_not_awaited()
        finally:
            await engine.aclose()

    asyncio.run(run())


def test_local_vocabulary_is_not_part_of_remote_requests():
    cfg = ASRConfig(mode="http", local_context="private-term", language="zh", api_key_cleared=True)
    client = AsyncMock()
    client.post.return_value = SimpleNamespace(status_code=200, json=lambda: {"text": "ok"})
    ws = AsyncMock()
    ws.__aiter__.return_value = ['{"final":"ok"}']
    connect = AsyncMock(return_value=ws)
    engine = DynamicASR(cfg, http_asr=HttpFastASR(cfg, http_client=client),
                        ws_asr=WebSocketStreamingASR(cfg, connect=connect))

    async def run():
        try:
            assert (await engine.transcribe(bytes(640), 16000)).text == "ok"
            cfg.mode = "ws"
            assert (await engine.transcribe(bytes(640), 16000)).text == "ok"
        finally:
            await engine.aclose()

    asyncio.run(run())
    assert client.post.call_args.kwargs["data"] == {"model": cfg.model, "language": "zh"}
    assert cfg.local_context not in repr((client.mock_calls, connect.mock_calls, ws.mock_calls))


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import bench_speech

    return bench_speech


def test_scoring_separates_splits_and_prompt_insertions(bench):
    scores = bench.Scores()
    scores.score("请切换到 Cursor", ["请切换到CURSOR。"])
    scores.score("打开飞书", ["打开飞", "书"])
    scores.score("树上有一只飞鼠", ["树上有一只飞书"])
    scores.score("不要删除", [])
    assert (scores.name_hits, scores.names) == (1, 2)
    assert (scores.false_insertions, scores.controls) == (1, 2)
    assert (scores.exact, scores.split, scores.missing, scores.errors) == (1, 1, 1, 5)


@pytest.mark.parametrize("preview", [False, True])
def test_replay_counts_only_current_pause_and_actual_silent_windows(bench, preview):
    cfg = VADConfig(adaptive_endpoint=preview, start_ms=64, hangover_ms=500, streaming_partial=False)
    vad = SileroVAD(cfg, prob_fn=lambda pcm: float(bool(pcm[0])))
    speech, quiet = b"\x01\x00" * 512, bytes(1024)
    pcm = speech * 10 + quiet * 10 + speech * 10 + quiet * 20
    asr = AsyncMock()
    events = [ASREvent("不要删除这个文件", elapsed_ms=12)]
    if preview:
        events.insert(0, ASREvent("不要", elapsed_ms=8))
    asr.transcribe.side_effect = events
    scores = bench.Scores()
    assert asyncio.run(bench.replay_vad(vad, asr, pcm, 960, scores)) == ["不要删除这个文件"]
    assert scores.silence_ms == [512]  # Silero rounds up to the next 32 ms window.
    assert scores.reused == int(preview)
    assert scores.preview_ms == ([8, 12] if preview else [])
    assert scores.decode_ms == ([] if preview else [12])


def test_compare_uses_identical_audio_and_fixed_context_without_transcripts(bench, monkeypatch, capsys):
    cfg = AppConfig()
    cfg.asr.local_context = "不应加载的本地词表"
    args = SimpleNamespace(voice="test", compare_context=True, limit=2, pause=400)
    synth = Mock(side_effect=[b"\x01\x00" * 9600, b"\x02\x00" * 9600])
    monkeypatch.setattr(bench, "synthesize", synth)
    monkeypatch.setattr(bench, "SileroVAD", lambda cfg: SileroVAD(cfg, prob_fn=lambda pcm: float(bool(pcm[0]))))
    calls = []

    async def transcribe(pcm, rate):
        calls.append((pcm, cfg.asr.local_context))
        return ASREvent("不应输出的转写", elapsed_ms=1.5)

    asr = SimpleNamespace(prewarm=AsyncMock(), transcribe=transcribe)
    asyncio.run(bench.benchmark(cfg, asr, args))
    assert synth.call_count == 2
    assert calls[0][1] == ""
    assert len(calls) == 9  # One cold decode, two arms x (whole + VAD) x two cases.
    for a, b in [(1, 3), (2, 4), (5, 7), (6, 8)]:
        assert calls[a][0] == calls[b][0]
        assert {calls[a][1], calls[b][1]} == {"", " ".join(bench.TERMS)}
    output = capsys.readouterr().out
    assert "不应输出的转写" not in output
    reports = [json.loads(line) for line in output.splitlines()[-2:]]
    assert [r["context"] for r in reports] == [False, True]
    assert all(r["whole"]["decode_ms"]["n"] == r["decode_ms"]["n"] == 2 for r in reports)


def test_live_replay_reports_stages_without_printing_session_text(bench, monkeypatch, capsys):
    cfg = AppConfig(vad=VADConfig(adaptive_endpoint=True, hangover_ms=512, streaming_partial=False))
    cfg.agent.instant_shortcuts = False
    monkeypatch.setattr("skydive_agent.agent.runtime.make_vad",
                        lambda cfg: SileroVAD(cfg, prob_fn=lambda pcm: float(any(pcm))))
    monkeypatch.setattr(bench, "synthesize", lambda *args: b"\x00\x40" * 7680)
    sleep = asyncio.sleep
    monkeypatch.setattr(bench.asyncio, "sleep", lambda _: sleep(0))
    texts = ["往下滑", "再往下滑", "查看最近的包年", "查看最近的包年费用", "不要", "不要删除这个文件"]
    asr = SimpleNamespace(name=QWEN_NAME, prewarm=AsyncMock(),
                          transcribe=AsyncMock(side_effect=[ASREvent(s) for s in texts]))
    asyncio.run(bench.replay_live(cfg, asr, "test"))
    output = capsys.readouterr().out
    assert not any(text in output for text in texts)
    report = json.loads(output.splitlines()[-1])
    assert all(report[k]["n"] == 4 for k in ("speech_to_vad_ms", "vad_to_final_ms", "speech_to_final_ms"))
