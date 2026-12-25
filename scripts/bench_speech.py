"""Offline macOS replay. --compare-context pairs whole-clip and Silero decodes.

Only fixed synthetic terms and system voices are used. Offline VAD timings are
audio offsets; --live is the paced end-to-transcript measurement.
"""
import argparse
import asyncio
import json
import re
import subprocess
import tempfile
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field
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

# The same list is given to every prompted clip, including negatives. Never use
# personal config terms here: even a spurious model insertion could leak them.
TERMS = ("飞书", "Cursor", "钉钉", "通义千问", "Visual Studio Code")
CONTEXT_CASES = [
    ("请帮我打开飞书",), ("请切换到 Cursor",), ("树上有一只飞鼠",),
    ("请帮我把", "文档发到钉钉"), ("不要", "删除这个文件"),
    ("查一下通义千问的用法",), ("打开 Visual Studio Code",),
    ("我想知道", "这两个套餐有什么区别"),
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


def timings(samples):
    if not samples:
        return {"n": 0, "p50": None, "p95": None}
    p50, p95 = np.percentile(samples, [50, 95])
    return {"n": len(samples), "p50": round(float(p50), 1), "p95": round(float(p95), 1)}


@dataclass
class Scores:
    cases: int = 0
    errors: int = 0
    chars: int = 0
    exact: int = 0
    split: int = 0
    missing: int = 0
    names: int = 0
    name_hits: int = 0
    controls: int = 0
    false_insertions: int = 0
    reused: int = 0
    decode_ms: list[float] = field(default_factory=list)
    preview_ms: list[float] = field(default_factory=list)
    silence_ms: list[float] = field(default_factory=list)
    tail_ms: list[float] = field(default_factory=list)

    def score(self, reference, results):
        reference = normalize(reference)
        segments = [normalize(text) for text in results]
        decoded = "".join(segments)
        self.cases += 1
        self.errors += distance(reference, decoded)
        self.chars += len(reference)
        self.exact += decoded == reference and len(results) == 1
        self.split += len(results) > 1
        self.missing += not decoded
        expected = {normalize(t) for t in TERMS if normalize(t) in reference}
        heard = {normalize(t) for t in TERMS if any(normalize(t) in s for s in segments)}
        self.names += len(expected)
        self.name_hits += len(expected & heard)
        self.controls += not expected
        self.false_insertions += not expected and bool(heard)

    def summary(self, *, whole=False):
        report = dict(cases=self.cases, exact=self.exact, missing=self.missing, errors=self.errors,
                      chars=self.chars, cer=round(self.errors / self.chars, 4), name_hits=self.name_hits,
                      names=self.names, false_insertions=self.false_insertions, controls=self.controls,
                      decode_ms=timings(self.decode_ms))
        if not whole:
            tail = timings(self.tail_ms)
            report.update(split=self.split, reused=self.reused, preview_ms=timings(self.preview_ms),
                          vad_silence_ms=timings(self.silence_ms), median_tail_ms=tail["p50"], tail_ms=tail)
        return report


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
        cfg.agent.interaction_mode = "off"
        cfg.agent.interaction_preview = cfg.agent.interaction_endpoint = False
        cfg.llm.dialect, cfg.llm.model, cfg.llm.base_url = "deepseek", "offline", ""
        await asr.prewarm()
        base = SkyDiveRuntime(cfg, llm=object(), asr=asr)
        session = SkydiveAppSession(AsyncMock(), base)
        loop = asyncio.get_running_loop()
        endpoints = []
        finals = []

        async def observe(kind, **data):
            if kind == "live.activity" and data.get("who") == "user" and data.get("active") is False:
                endpoints.append((loop.time() - start) * 1000)

        async def record(text, *, source, **kwargs):
            finals.append((normalize(text), (loop.time() - start) * 1000))

        session.emit = observe
        session._start_task = record
        try:
            # The legacy session prints partial transcripts and labels any input as microphone audio.
            with redirect_stdout(None):
                start = loop.time()
                for pos in range(0, len(pcm), 1920):
                    await asyncio.sleep(max(0, start + (pos + 1920) / 48000 - loop.time()))
                    await session.handle_binary(MEDIA_HEADER.pack(2, pos / 48000, pos // 1920) + pcm[pos:pos + 1920])
                await asyncio.gather(*session._asr_tasks)
            print(json.dumps(dict(cases=len(cases), endpoints=len(endpoints), finals=len(finals))))
            if len(endpoints) != len(cases) or [text for text, _ in finals] != ["".join(parts) for parts in cases]:
                raise SystemExit("Utterances were split, merged or misrecognized")
            print(json.dumps(dict(
                speech_to_vad_ms=timings([v - end for v, end in zip(endpoints, ends)]),
                vad_to_final_ms=timings([t - v for (_, t), v in zip(finals, endpoints)]),
                speech_to_final_ms=timings([t - end for (_, t), end in zip(finals, ends)]),
            )))
        finally:
            session._discard_pending_speech()
            await session.runtime.aclose()
            await base.aclose()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voice", default="Tingting")
    parser.add_argument("--pause", type=int, default=400)
    parser.add_argument("--baseline", action="store_true", help="Previous 300 ms endpoint and auto language")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", action="store_true", help="Replay synthetic continuous PCM in real time")
    modes.add_argument("--compare-context", action="store_true",
                       help="A/B a fixed synthetic vocabulary on identical whole clips and VAD streams")
    parser.add_argument("--no-preview", action="store_true",
                        help="Disable pause and partial decoding without changing language or pre-roll")
    parser.add_argument("--limit", type=int, help="Use only the first N offline cases")
    parser.add_argument("--language", choices=["auto", "zh"])
    args = parser.parse_args()
    if args.limit is not None and (args.live or args.limit < 1):
        parser.error("--limit requires a positive offline case count")
    if not 0 <= args.pause <= 10000:
        parser.error("--pause must be between 0 and 10000 ms")
    cfg = load_config("config.toml")
    if args.baseline:
        cfg.vad.pre_roll_ms = 0
        cfg.vad.silero_release_threshold = None
        cfg.vad.hangover_ms = 300
        cfg.vad.adaptive_endpoint = False
        cfg.asr.local_language = cfg.asr.language = ""
    if args.language:
        cfg.asr.local_language = cfg.asr.language = "" if args.language == "auto" else args.language
    if args.no_preview:
        cfg.vad.adaptive_endpoint = cfg.vad.streaming_partial = False
    cfg.asr.mode = "local"
    cfg.asr.local_engine = "qwen3-0.6b"
    cfg.asr.local_context = ""
    cfg.agent.instant_shortcuts = False
    asr = make_asr(cfg.asr)
    try:
        if args.live:
            await replay_live(cfg, asr, args.voice)
        else:
            await benchmark(cfg, asr, args)
    finally:
        await asr.aclose()


async def replay_vad(vad, asr, pcm, spoken_end_ms, scores):
    """Feed 40 ms packets without wall-clock pacing. Only reuse a matching pause."""
    vad.reset()
    results = []
    preview_id, preview_text = 0, ""
    for start in range(0, len(pcm), 1280):
        chunk = pcm[start:start + 1280]
        for event in vad.feed(chunk):
            if event.kind == "speech_pause":
                ev = await asr.transcribe(event.pcm, 16000)
                scores.preview_ms.append(ev.elapsed_ms)
                if ev.text:
                    wait = speech_endpoint_ms(ev.text, vad.cfg.hangover_ms, target="macos",
                                              instant_shortcuts=False)
                    if vad.set_pause_endpoint(event.pause_id, wait):
                        preview_id, preview_text = event.pause_id, ev.text
            elif event.kind == "speech_end":
                if event.pause_id and event.pause_id == preview_id:
                    results.append(preview_text)
                    scores.reused += 1
                else:
                    ev = await asr.transcribe(event.pcm, 16000)
                    scores.decode_ms.append(ev.elapsed_ms)
                    results.append(ev.text)
                scores.silence_ms.append(event.trailing_silence_ms)
                tail_ms = (start + len(chunk)) / 32 - spoken_end_ms
    if results:
        scores.tail_ms.append(tail_ms)
    return results


async def benchmark(cfg, asr, args):
    if cfg.vad.sample_rate != 16000:
        raise ValueError("Speech replay requires 16 kHz Silero")
    vad = SileroVAD(cfg.vad)
    cases = (CONTEXT_CASES if args.compare_context else CASES)[:args.limit]
    contexts = ["", " ".join(TERMS)] if args.compare_context else [""]
    segmented = [Scores() for _ in contexts]
    whole = [Scores() for _ in contexts]
    cfg.asr.local_context = ""
    start = time.perf_counter()
    await asr.prewarm()
    load_ms = (time.perf_counter() - start) * 1000
    with tempfile.TemporaryDirectory() as tmp:
        for i, parts in enumerate(cases):
            reference = "".join(parts)
            spoken = bytes(48 * args.pause).join(
                synthesize(args.voice, part, Path(tmp) / "sample.aiff") for part in parts
            )
            clip = resample_pcm16(spoken, 24000, 16000)
            pcm = bytes(32 * 320) + clip + bytes(32 * 1500)
            if i == 0:
                first = await asr.transcribe(clip, 16000)
                print(json.dumps(dict(load_ms=round(load_ms, 1), first_decode_ms=round(first.elapsed_ms, 1))))
            # Alternate order; both arms share the same loaded model, samples and fixed term list.
            arms = range(len(contexts))
            for arm in (arms if i % 2 == 0 else reversed(arms)):
                cfg.asr.local_context = contexts[arm]
                if args.compare_context:
                    ev = await asr.transcribe(clip, 16000)
                    whole[arm].decode_ms.append(ev.elapsed_ms)
                    whole[arm].score(reference, [ev.text])
                results = await replay_vad(vad, asr, pcm, 320 + len(clip) / 32, segmented[arm])
                segmented[arm].score(reference, results)
                if normalize("".join(results)) != normalize(reference) or len(results) != 1:
                    print(json.dumps(dict(case=i + 1, context=bool(arm), segments=len(results), exact=False)))
    for arm, context in enumerate(contexts):
        report = dict(voice=args.voice, pause=args.pause, context=bool(context),
                      language=cfg.asr.language or cfg.asr.local_language or "auto",
                      preview=cfg.vad.adaptive_endpoint, **segmented[arm].summary())
        if args.compare_context:
            report["whole"] = whole[arm].summary(whole=True)
        print(json.dumps(report))


if __name__ == "__main__":
    asyncio.run(main())
