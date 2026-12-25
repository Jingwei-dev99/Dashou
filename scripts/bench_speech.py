"""Offline macOS Chinese command replay. Uses system voices, not the microphone."""
import argparse
import asyncio
import json
import re
import statistics
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np

from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession, resample_pcm16, speech_endpoint_ms
from skydive_agent.audio.asr import make_asr
from skydive_agent.audio.vad import SileroVAD
from skydive_agent.config import load_config


# Split phrases are synthesized independently so the pause duration is controlled.
CASES = [
    ("开始录屏",), ("停止录屏",), ("往下滑",), ("再往上翻一页",),
    ("点击个人",), ("点击企业",), ("不要点击确认",), ("清空画笔",),
    ("帮我看看屏幕上显示的错误信息",), ("把这个窗口移到左边",),
    ("查看最近的包年", "费用"), ("请帮我把", "这个页面往下滚一页"),
    ("我想知道", "这两个套餐有什么区别"), ("先打开浏览器", "然后搜索中文语音识别"),
    ("请告诉我", "今天星期几"), ("不要", "删除这个文件"),
]


def synthesize(voice, text, path):
    subprocess.run(["say", "-v", voice, "-r", "190", "-o", str(path), text], check=True)
    audio = subprocess.check_output([
        "ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", "24000", "-f", "s16le", "-",
    ])
    samples = np.frombuffer(audio, np.int16)
    active = np.flatnonzero(np.abs(samples.astype(np.int32)) > 130)
    if not active.size:
        raise ValueError("No audio from local voice")
    return samples[active[0]:active[-1] + 1].tobytes()


def normalize(text):
    return re.sub(r"[\W_]+", "", text.lower())


def distance(reference, decoded):
    row = list(range(len(decoded) + 1))
    for i, a in enumerate(reference, 1):
        prev, row = row, [i]
        for j, b in enumerate(decoded, 1):
            row.append(min(prev[j] + 1, row[j - 1] + 1, prev[j - 1] + (a != b)))
    return row[-1]


async def replay_live(cfg, asr, voice):
    """Pace one continuous stream through the desktop protocol, stopping before execution."""
    cases = [("往下滑",), ("再往下滑",), ("查看最近的包年", "费用"), ("不要", "删除这个文件")]
    with tempfile.TemporaryDirectory() as tmp:
        pcm = bytes(48 * 300)
        ends = []
        for i, parts in enumerate(cases):
            pause = 650 if i == 3 else 400
            pcm += bytes(48 * pause).join(synthesize(voice, part, Path(tmp) / "s.aiff") for part in parts)
            ends.append(len(pcm) / 48)
            pcm += bytes(48 * (550 if i < 2 else 1100))
        cfg.context.runs_dir = tmp
        cfg.agent.dry_run = True
        cfg.agent.auto_capture_screen = cfg.agent.early_action_on_partial = cfg.agent.proactive_screen_watch = False
        cfg.agent.onejev_port = 0
        cfg.llm.dialect, cfg.llm.model, cfg.llm.base_url = "deepseek", "offline", ""
        await asr.prewarm()
        base = SkyDiveRuntime(cfg, llm=object(), asr=asr)
        session = SkydiveAppSession(AsyncMock(), base)
        loop = asyncio.get_running_loop()
        finals = []

        async def record(text, *, source):
            finals.append((normalize(text), round((loop.time() - start) * 1000)))

        session._start_task = record
        try:
            start = loop.time()
            for pos in range(0, len(pcm), 1920):
                await asyncio.sleep(max(0, start + (pos + 1920) / 48000 - loop.time()))
                await session.handle_binary(MEDIA_HEADER.pack(2, pos / 48000, pos // 1920) + pcm[pos:pos + 1920])
            await asyncio.gather(*session._asr_tasks)
            print("Finals:", finals)
            if [text for text, _ in finals] != ["".join(parts) for parts in cases]:
                raise SystemExit("Utterances were split, merged or misrecognized")
            print("Final lag ms:", [round(t - end) for (_, t), end in zip(finals, ends)])
        finally:
            session._discard_pending_speech()
            await session.runtime.aclose()
            await base.aclose()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="Tingting")
    parser.add_argument("--pause", type=int, default=400)
    parser.add_argument("--baseline", action="store_true", help="Previous 300 ms endpoint and auto language")
    parser.add_argument("--live", action="store_true", help="Replay synthetic continuous PCM in real time")
    parser.add_argument("--language", choices=["auto", "zh"])
    args = parser.parse_args()
    cfg = load_config("config.toml")
    if args.baseline:
        cfg.vad.pre_roll_ms = 0
        cfg.vad.silero_release_threshold = None
        cfg.vad.hangover_ms = 300
        cfg.vad.adaptive_endpoint = False
        cfg.asr.local_language = cfg.asr.language = ""
    if args.language:
        cfg.asr.local_language = cfg.asr.language = "" if args.language == "auto" else args.language
    cfg.asr.mode = "local"
    cfg.asr.local_engine = "qwen3-0.6b"
    cfg.agent.instant_shortcuts = False
    asr = make_asr(cfg.asr)
    try:
        if args.live:
            await replay_live(cfg, asr, args.voice)
        else:
            await benchmark(cfg, asr, args)
    finally:
        await asr.aclose()


async def benchmark(cfg, asr, args):
    vad = SileroVAD(cfg.vad)
    errors = chars = exact = split = missing = 0
    tails = []
    with tempfile.TemporaryDirectory() as tmp:
        for parts in CASES:
            vad.reset()
            reference = "".join(parts)
            spoken = bytes(48 * args.pause).join(
                synthesize(args.voice, part, Path(tmp) / "sample.aiff") for part in parts
            )
            pcm = bytes(48 * 320) + spoken + bytes(48 * 1500)
            results = []
            preview = {}
            for start in range(0, len(pcm), 1920):
                chunk = resample_pcm16(pcm[start:start+1920], 24000, 16000)
                for event in vad.feed(chunk):
                    if event.kind == "speech_pause":
                        text = (await asr.transcribe(event.pcm, 16000)).text
                        if text:
                            endpoint = speech_endpoint_ms(text, cfg.vad.hangover_ms, target="macos",
                                                          instant_shortcuts=False)
                            if vad.set_pause_endpoint(event.pause_id, endpoint):
                                preview[event.pause_id] = text
                    elif event.kind == "speech_end":
                        results.append(preview.get(event.pause_id) or (await asr.transcribe(event.pcm, 16000)).text)
                        tail_ms = round((start + 1920 - len(spoken)) / 48 - 320)
            if results:
                tails.append(tail_ms)
            decoded = normalize("".join(results))
            errors += distance(reference, decoded)
            chars += len(reference)
            exact += decoded == reference and len(results) == 1
            split += len(results) > 1
            missing += not decoded
            print(reference, "=>", results)
    print(json.dumps(dict(voice=args.voice, pause=args.pause, cases=len(CASES), exact=exact,
                          split=split, missing=missing, errors=errors, chars=chars,
                          cer=round(errors/chars, 4), median_tail_ms=statistics.median(tails) if tails else None)))


if __name__ == "__main__":
    asyncio.run(main())
