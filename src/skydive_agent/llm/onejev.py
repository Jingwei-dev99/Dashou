"""Loopback-only OneJev scoring. The harness, not the model, owns the action allowlist."""
from __future__ import annotations

import asyncio
import re
import time
from enum import StrEnum

import httpx

from ..config import AgentConfig
from ..types import ScreenFrame


class Route(StrEnum):
    VISION = "vision"
    TEXT = "text"
    PAGE_UP = "pageup"
    PAGE_DOWN = "pagedown"
    CLOCK = "clock"
    DATE = "date"


_SCROLL = re.compile(
    r"(?:请你?)?(?:帮我|给我)?(?:把)?(?:当前)?(?:页面|网页|屏幕|这一页|这个页面)?(?:再|继续)?"
    r"(?:往|向)([上下])(?:翻|滑动?|滚动?)(?:一页|一屏|一下|一整页)?(?:吧|好吗|可以吗)?"
    r"|(?:please |can you )?scroll (?:the |this )?(?:page |screen )?(up|down)(?: one page| a page)?",
    re.I,
)
_CLOCK = re.compile(r"(?:请问|告诉我)?现在(?:是)?(?:几点(?:钟|了)?|什么时间)|what time is it(?: now)?", re.I)
_DATE = re.compile(r"(?:请问|告诉我)?今天(?:是)?(?:几月几[号日]|几号|星期几|周几)|what(?:'s| is) (?:the date today|today's date)", re.I)
_QUESTION = re.compile(
    r"(?:请问|请|帮我)?(?:什么是|解释|介绍|为什么|怎么|如何|谁是|讲讲|简述)|"
    r"(?:what|how|why|who|when|explain|describe|define)\b", re.I,
)
_CONTEXT = re.compile(
    r"这|那|它|刚才|之前|上面|下面|当前|屏幕|截图|图片|画面|窗口|页面|网页|按钮|报错|选中|文件|"
    r"搜索|查一下|帮我把|操作|"
    r"\b(?:this|that|it|these|those|my|previous|current|above|below|screen|image|page|window|file|"
    r"search)\b", re.I,
)
_ACTION = re.compile(
    r"点击|打开|关闭|按下|翻页|滚动|[上下]滑|输入|填写|删除|发送|付款|购买|授权|允许|同意|批准|确认|提交|安装|"
    r"提醒|盯着|监[控视]|一旦|之后|然后|接着|再帮|并[且帮]|"
    r"\b(?:click|open|close|press|scroll|type|delete|send|pay|buy|allow|approve|confirm|submit|"
    r"install|remind|watch|monitor|then|after)\b", re.I,
)


def _candidate(text: str, target: str) -> Route:
    if not text or len(text) > 180 or "\n" in text:
        return Route.VISION
    phrase = text.strip().rstrip("。.!！?？")
    if _CLOCK.fullmatch(phrase):
        return Route.CLOCK
    if _DATE.fullmatch(phrase):
        return Route.DATE
    if target == "macos" and not text.endswith(("?", "？")) and (m := _SCROLL.fullmatch(phrase)):
        return Route.PAGE_UP if m[1] == "上" or (m[2] or "").lower() == "up" else Route.PAGE_DOWN
    if _QUESTION.match(phrase) and not _CONTEXT.search(phrase) and not _ACTION.search(phrase):
        return Route.TEXT
    return Route.VISION


_CHECKS = {
    Route.PAGE_UP: "The user only asks to scroll UP one screen in the active window.",
    Route.PAGE_DOWN: "The user only asks to scroll DOWN one screen in the active window.",
    Route.CLOCK: "The user only asks for the current local time.",
    Route.DATE: "The user only asks for today's local date or weekday.",
    Route.TEXT: "A complete standalone general knowledge question. No screen, history, tools or actions needed.",
}


class OneJevGate:
    def __init__(self, cfg: AgentConfig) -> None:
        self._url = f"http://127.0.0.1:{cfg.onejev_port}/v1/systemone"
        self._timeout = cfg.onejev_timeout_s
        self._route_timeout = cfg.onejev_route_timeout_s
        self._threshold = cfg.onejev_route_threshold
        self._client = httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=self._timeout)

    async def score(self, frame: ScreenFrame) -> float:
        payload = {
            "state": {"task": "Monitor the latest build or coding task.", "screen": "<image:1>"},
            "media": [{"type": "image", "data": frame.data_url()}],
            "questions": {
                "failed": {
                    "type": "noul",
                    "instructions": "Has the CURRENT run ended in failure? Ignore earlier runs.",
                    "criteria": {
                        "true": "Current build or test failed or exited with a nonzero code.",
                        "false": "Still running, warning, retry, passed, or no clear final failure.",
                    },
                },
                "approval": {
                    "type": "noul",
                    "instructions": "Is there a visible prompt asking the user for permission right now?",
                    "criteria": {
                        "true": "The user must choose whether to approve, allow or deny an action.",
                        "false": "No pending permission prompt, or the user already answered.",
                    },
                },
            },
        }
        return max(await self._scores(payload, images=1, timeout=self._timeout))

    async def _scores(self, payload: dict, *, images: int, timeout: float) -> list[float]:
        async with asyncio.timeout(timeout):
            response = await self._client.post(self._url, json=payload)
            response.raise_for_status()
            data = response.json()
        count = data["qev"]["media"]["images"]
        if type(count) is not int or count != images:
            raise ValueError("Unexpected number of OneJev images")
        scores = [data["answers"][key]["noul"] for key in payload["questions"]]
        if any(type(s) not in (int, float) or not 0 <= s <= 1 for s in scores):
            raise ValueError("Invalid OneJev score")
        return scores

    async def _confirm(self, name: str, condition: str, **state: str) -> bool:
        payload = {
            "state": state,
            "questions": {"match": {
                "type": "noul", "instructions": "Does the following condition hold?",
                "criteria": {"true": condition, "false": "Anything else, ambiguous, negated or incomplete."},
            }},
        }
        start = time.monotonic()
        try:
            score, = await self._scores(payload, images=0, timeout=self._route_timeout)
        except (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError) as exc:
            print(f"[OneJev route] check={name} fallback={type(exc).__name__}", flush=True)
            return False
        elapsed = time.monotonic() - start
        accept = score >= self._threshold and elapsed <= self._route_timeout
        print(f"[OneJev route] check={name} score={score:.3f} ms={elapsed*1000:.1f} accept={accept}", flush=True)
        return accept

    async def route(self, text: str, *, target: str) -> Route:
        candidate = _candidate(text, target)
        if candidate != Route.VISION and await self._confirm(candidate, _CHECKS[candidate], utterance=text):
            return candidate
        return Route.VISION

    async def ready_for_partial(self, text: str, *, target: str) -> bool:
        if (len(text) > 180 or _candidate(text, target) != Route.VISION or _ACTION.search(text)
                or re.search(r"(?:[的把和在给到]|这个|那个|\b(?:the|a|to|and|of|on))[\s.。,…]*$", text, re.I)):
            return False
        return await self._confirm(
            "partial", "A complete, unambiguous request to inspect the current screen now. "
            "All required details are present.", utterance=text,
        )

    async def answer_complete(self, text: str, answer: str) -> bool:
        if (not answer.strip() or len(answer) > 600 or len(text) > 180 or _ACTION.search(text)
                or not (_QUESTION.match(text) or text.endswith(("?", "？")) or re.search(r"多少|什么|几[个元]|吗", text))):
            return False
        return await self._confirm(
            "finish", "A single read-only question has been directly answered. "
            "No unfinished request, action, future watch, clarification or further step is needed.",
            question=text, answer=answer,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
