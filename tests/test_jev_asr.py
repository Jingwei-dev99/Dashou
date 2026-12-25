import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from skydive_agent import config
from skydive_agent.audio import asr


def test_jev_uses_qwen_even_if_remote_model_is_configured(monkeypatch, tmp_path):
    monkeypatch.setattr(config.sys, "platform", "darwin")
    monkeypatch.setenv("SKYDIVE_JEV_EDITION", "1")
    monkeypatch.setenv("SKYDIVE_ASR_MODE", "local")
    monkeypatch.setenv("SKYDIVE_ASR_MODEL", "remote-model")
    monkeypatch.setattr(config, "_load_local_env", lambda path: None)
    path = tmp_path / "config.toml"
    path.write_text('[asr]\nlocal_language = "zh"\n')
    cfg = config.load_config(path).asr
    engine = asr.make_asr(cfg)
    assert engine.name == asr.QWEN_NAME
    cfg.mode = "http"
    assert engine.name == "http:remote-model"
    cfg.mode = "local"
    assert engine.name == asr.QWEN_NAME
    asyncio.run(engine.aclose())


def test_jev_does_not_fall_back_on_load_failure(monkeypatch):
    cfg = config.ASRConfig(local_engine="qwen3-0.6b")
    engine = asr.make_asr(cfg)
    failure = Mock(side_effect=RuntimeError("missing weights"))
    monkeypatch.setattr(asr.LocalQwenASR, "_ensure_loaded_sync", failure)
    other = Mock(side_effect=AssertionError("unexpected fallback"))
    monkeypatch.setattr(asr, "LocalSenseVoiceASR", other)
    monkeypatch.setattr(asr, "HttpFastASR", other)

    async def run():
        try:
            with pytest.raises(RuntimeError, match="missing weights"):
                await engine.prewarm()
            with pytest.raises(RuntimeError, match="missing weights"):
                await engine.transcribe(bytes(640), 16000)
            other.assert_not_called()
        finally:
            await engine.aclose()

    asyncio.run(run())


def test_qwen_reuses_one_worker_and_passes_pcm_and_language():
    cfg = config.ASRConfig(local_language="zh")
    engine = asr.LocalQwenASR(cfg)
    calls = []

    def decode(audio, *, language):
        samples, rate = audio
        calls.append((threading.get_ident(), samples[0], rate, language))
        return SimpleNamespace(text=" 往下滑。 ")

    engine._session = SimpleNamespace(transcribe=decode)

    async def run():
        try:
            await engine.prewarm()
            pcm = b"\x00\x40" * 320
            assert (await engine.transcribe(pcm, 16000)).text == "往下滑。"
            cfg.language = "en"
            await engine.transcribe(pcm, 16000)
            cfg.language = cfg.local_language = ""
            await engine.transcribe(pcm, 16000)
            worker = calls[0][0]
            assert worker != threading.get_ident()
            assert calls == [(worker, 0.5, 16000, lang) for lang in ("Chinese", "English", None)]
        finally:
            await engine.aclose()

    asyncio.run(run())
