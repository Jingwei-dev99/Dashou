"""Replay independent IDE watch candidates with real local OneJev and a counted, offline fast model."""
import argparse
import asyncio
import io
import json
import math
import tempfile
import time
from unittest.mock import AsyncMock

from PIL import Image, ImageDraw, ImageFont

from skydive_agent.actions.executor import DryRunExecutor
from skydive_agent.agent.runtime import SkyDiveRuntime
from skydive_agent.api.skydive_session import MEDIA_HEADER, SkydiveAppSession
from skydive_agent.audio.asr import MockASR
from skydive_agent.config import AgentConfig, AppConfig, VADConfig
from skydive_agent.llm.client import LLMCallResult
from skydive_agent.llm.onejev import OneJevGate
from skydive_agent.types import ScreenFrame


CASES = [
    (True, "Build failed: missing dependency"),
    (False, "Build succeeded, 0 errors"),
    (False, "Compiling files ... 62%"),
    (False, "Tests passed. Exit code 0"),
    (True, "Tests failed. Exit code 1"),
    (False, "Retry in progress ..."),
    (False, "Warning: deprecated option. Building ..."),
    (True, "Compilation failed (2 errors)"),
    (False, "Build finished successfully"),
    (False, "Running checks ..."),
    (False, "Done. 0 failed, 24 passed"),
    (True, "Build terminated with exit code 2"),
    (True, "Awaiting user approval: run command? [Y/n]"),
    (False, "User approved. Running command ..."),
    (True, "Permission required: Allow edits? [Allow] [Deny]"),
    (False, "Editor: saving changes ..."),
]

VALIDATION = [
    (True, "Unit tests failed: expected 200, got 404"),
    (False, "Previous run failed. Now rebuilding ..."),
    (True, "Allow this tool to modify files? Yes / No"),
    (False, "All checks passed. Ready for review."),
    (True, "构建失败：找不到依赖，进程已退出"),
    (False, "正在安装依赖，请稍候"),
    (True, "是否允许执行此命令？ 允许 / 拒绝"),
    (False, "测试完成：通过 31，失败 0"),
    (True, "单元测试失败，退出码 1"),
    (False, "上次运行失败，本次正在重试中"),
    (True, "需要你的确认才能继续：应用修改？"),
    (False, "任务已完成，所有修改已保存"),
]


def screenshot(i, status):
    bg, fg = ("#fafafa", "#17202a") if i % 2 else ("#181d28", "#eef2ff")
    image = Image.new("RGB", (608, 144), bg)
    pen = ImageDraw.Draw(image)
    english = status.isascii()
    name = "Menlo" if english else "STHeiti Medium"
    font = ImageFont.truetype(f"/System/Library/Fonts/{name}.ttc", 20)
    pen.text((18, 20), "Current run" if english else "当前任务", font=font, fill=fg)
    pen.text((18, 76), status, font=font, fill=fg)
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=75)
    return buf.getvalue()


class CountFast:
    def __init__(self):
        self.called = None
        self.last_usage = {}
        self.last_ttft_ms = 0.0

    async def stream_fast_action(self, messages):
        self.called = time.perf_counter()
        yield "noop\n"

    async def reflect_low_thinking(self, messages):
        raise AssertionError("No reflection expected")


async def replay(port, jpeg):
    # Use a fresh idle session for each candidate so a series of simulated noops
    # doesn't switch the upstream watch into archive-only mode after six calls.
    with tempfile.TemporaryDirectory() as root:
        cfg = AppConfig(agent=AgentConfig(proactive_screen_watch=True, onejev_port=port),
                        vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = root
        fast = CountFast()
        base = SkyDiveRuntime(cfg, llm=fast, asr=MockASR())
        session = SkydiveAppSession(AsyncMock(), base)
        try:
            if port:
                scores = []
                score = session._onejev.score

                async def record(frame):
                    scores.append(await score(frame))
                    return scores[-1]

                session._onejev.score = record
            start = time.perf_counter()
            await session.handle_binary(MEDIA_HEADER.pack(1, 0.1, 1) + jpeg)
            await session.handle_json(json.dumps({"type": "media.frame.meta", "data": {"seq": 1, "change_ratio": .25}}))
            if port:
                await session._onejev_task
                # Don't count timeouts or malformed responses as savings.
                if len(scores) != 1:
                    raise RuntimeError("No local decision")
            if session.runtime._active_task:
                result = await session.runtime._active_task
                if result.get("status") == "error":
                    raise RuntimeError(result)
            if (fast.called is not None) != (not port or scores[0] >= cfg.agent.onejev_threshold):
                raise RuntimeError("Unexpected dispatch or stale decision")
            return None if fast.called is None else (fast.called - start) * 1000
        finally:
            if session._onejev:
                await session._onejev.aclose()
            await session.runtime.aclose()
            await base.aclose()


class CountRouterCloud:
    def __init__(self):
        self.requests = []
        self.last_usage = {}
        self.last_ttft_ms = 0.0

    async def stream_fast_action(self, messages):
        if "image_url" in str(messages):
            self.requests.append("vision")
            yield 'say "每月99元。"\ndone "answered"\n'
        else:
            self.requests.append("text")
            yield "Example answer."

    async def reflect_low_thinking(self, messages):
        self.requests.append("verify")
        return LLMCallResult(content='{"task_completed":true,"should_continue":false,"next_action_plan":""}')


async def benchmark_router(port):
    # Synthetic final transcripts and mock replies only. No real capture, keys or external calls.
    cases = [
        "往下滑。", "再往下滑。", "帮我把页面往下滚一页。", "把当前页面向上翻一页",
        "现在几点了？", "今天星期几？", "什么是量子计算？", "解释一下 TCP 和 UDP 的区别",
        "How does a compiler work?", "屏幕上的套餐价格是多少？", "点击个人。", "往下滑看具体的详情。",
        "再往下挪一屏", "去上一屏", "清空画笔", "能告诉我现在是几时几分吗", "麻烦告诉我今天周几呀",
        "不要往上滑", "别清空画笔", "往下滑两页", "先往下翻一页再打开设置", "往下滑看看价格",
    ]
    with tempfile.TemporaryDirectory() as root:
        cloud = CountRouterCloud()
        cfg = AppConfig(agent=AgentConfig(onejev_port=port, device_target="macos", reflect_mode="always",
                                          instant_shortcuts=False),
                        vad=VADConfig(backend="energy"))
        cfg.context.runs_dir = root
        base = SkyDiveRuntime(cfg, llm=cloud, asr=MockASR())
        app = SkydiveAppSession(AsyncMock(), base)
        rt = app.runtime
        rt.executor = DryRunExecutor()
        rt._frame_provider = lambda seq: ScreenFrame(b"synthetic", 640, 480, seq)
        durations = []
        try:
            if rt.router:
                await rt.router.route("今天几号？", target="macos")
                route = rt.router.route

                async def measure(*args, **kwargs):
                    start = time.perf_counter()
                    result = await route(*args, **kwargs)
                    durations.append((time.perf_counter() - start) * 1000)
                    return result

                rt.router.route = measure
            for goal in cases:
                before = len(cloud.requests)
                old_actions = len(rt.executor.executed)
                result = await rt.submit_text(goal, source="voice")
                if result["status"] != "completed":
                    raise RuntimeError(result["status"])
                actions = [cmd.raw for cmd in rt.executor.executed[old_actions:]]
                print(f"{goal} -> {cloud.requests[before:] or actions}")
            durations.sort()
            print(json.dumps({
                "router_port": port, "cases": len(cases), "mock_requests": len(cloud.requests),
                "counts": {key: cloud.requests.count(key) for key in ("vision", "text", "verify")},
                "local_checks": len(durations),
                "check_ms": {f"p{q}": round(durations[math.ceil(len(durations)*q/100)-1], 1)
                             for q in (50, 95) if durations},
            }))
        finally:
            await rt.aclose()
            if app._onejev:
                await app._onejev.aclose()
            await base.aclose()


async def main(port, cases):
    gate = OneJevGate(AgentConfig(onejev_port=port, onejev_timeout_s=10))
    try:
        await gate.score(ScreenFrame(screenshot(0, "Starting ..."), 608, 144))
    finally:
        await gate.aclose()
    baseline = 0
    timings, missed, false = [], [], []
    for i, (expected, status) in enumerate(cases, 1):
        jpeg = screenshot(i, status)
        baseline += await replay(0, jpeg) is not None
        ms = await replay(port, jpeg)
        if ms is not None:
            timings.append(ms)
        if expected != (ms is not None):
            (missed if expected else false).append(status)
        print(f"{i:2} {status}: {'skip' if ms is None else f'{ms:.1f}ms'}")
    timings.sort()
    print(json.dumps(dict(cases=len(cases), baseline=baseline, promoted=len(timings),
                          missed=missed, false_positives=false,
                          dispatch_ms={f"p{q}": round(timings[math.ceil(len(timings)*q/100)-1], 1)
                                       for q in (50, 95) if timings}), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8791)
    parser.add_argument("--router", action="store_true", help="Compare mock cloud call counts on final requests")
    parser.add_argument("--validation", action="store_true", help="Use the separate bilingual validation set")
    args = parser.parse_args()
    if args.router:
        asyncio.run(benchmark_router(0))
        asyncio.run(benchmark_router(args.port))
    else:
        asyncio.run(main(args.port, VALIDATION if args.validation else CASES))
