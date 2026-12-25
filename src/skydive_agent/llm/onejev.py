"""Loopback-only OneJev scoring. The harness, not the model, owns the action allowlist."""
from __future__ import annotations

import asyncio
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
    CLEAR = "clear"
    CLOCK = "clock"
    DATE = "date"


# All inputs get the same options. Never infer the candidate from the user's words.
_INTENTS = {
    "pageup": "向上滑动或往上滚动一次，翻到上一屏。",
    "pagedown": "向下滑动或往下滚动一次，翻到下一屏。",
    "clear": "仅清除助手绘制的临时标记、画笔或涂鸦。",
    "clock": "仅询问本地当前时间。",
    "date": "仅询问今天日期或星期。",
    "text": "独立知识问答或概念解释，无需访问画面、历史、实时数据或执行操作。",
    "vision": "依赖上下文、查看屏幕或需要读取界面显示的信息。",
    "complex": "多次、多页、滚到指定位置、需要看具体内容、多个步骤或条件。",
    "deny": "用户不希望执行、禁止、假设、引用他人话语。",
    "other": "其他任务、含糊或不完整。",
}
_ROUTE_QUESTIONS = {
    "route": {
        "type": "choice",
        "instructions": "用户正在用语音控制电脑。根据整句话选择意图。单独的滑动或继续滚动默认为一屏，含否定、条件或附加要求的不能执行快捷动作。",
        "criteria": _INTENTS,
    },
    "veto": {
        "type": "noul",
        "instructions": "是否应该避免把这句话当成简单的单步操作？",
        "criteria": {
            "true": "否定、询问、假设、举例、多步、多页、带有目标内容或其他条件。",
            "false": "直接要求单次操作，包括继续执行一次相同操作，不包含其他任务。",
        },
    },
}
_ACTION_ROUTES = {Route.PAGE_UP, Route.PAGE_DOWN, Route.CLEAR}
_ROUTES = {route.value: route for route in Route}
_VETO_THRESHOLD = 0.30
_REQUEST_ERRORS = (httpx.HTTPError, TimeoutError, ValueError, KeyError, TypeError)


def _score(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Invalid OneJev score")
    return float(value)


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

    async def _request(self, payload: dict, *, images: int, timeout: float) -> dict:
        async with asyncio.timeout(timeout):
            response = await self._client.post(self._url, json=payload)
            response.raise_for_status()
            data = response.json()
        count = data["qev"]["media"]["images"]
        if type(count) is not int or count != images:
            raise ValueError("Unexpected number of OneJev images")
        return data["answers"]

    async def _scores(self, payload: dict, *, images: int, timeout: float) -> list[float]:
        answers = await self._request(payload, images=images, timeout=timeout)
        return [_score(answers[key]["noul"]) for key in payload["questions"]]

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
        except _REQUEST_ERRORS as exc:
            print(f"[OneJev route] check={name} fallback={type(exc).__name__}", flush=True)
            return False
        elapsed = time.monotonic() - start
        accept = score >= self._threshold and elapsed <= self._route_timeout
        print(f"[OneJev route] check={name} score={score:.3f} ms={elapsed*1000:.1f} accept={accept}", flush=True)
        return accept

    async def route(self, text: str, *, target: str) -> Route:
        if not text.strip() or len(text) > 2048:
            return Route.VISION
        start = time.monotonic()
        try:
            answers = await self._request(
                {"state": {"utterance": text}, "questions": _ROUTE_QUESTIONS},
                images=0, timeout=self._route_timeout,
            )
            result = answers["route"]
            label = result["choice"]
            confidence = _score(result["confidence"])
            veto = _score(answers["veto"]["noul"])
            probs = result["probabilities"]
            if (result["type"] != "choice" or answers["veto"]["type"] != "noul"
                    or label not in _INTENTS or not isinstance(probs, dict) or probs.keys() != _INTENTS.keys()
                    or abs(sum(_score(p) for p in probs.values()) - 1) > 1e-5
                    or probs[label] != max(probs.values()) or probs[label] < confidence):
                raise ValueError("Invalid OneJev choice")
        except _REQUEST_ERRORS as exc:
            print(f"[OneJev route] fallback={type(exc).__name__}", flush=True)
            return Route.VISION
        elapsed = time.monotonic() - start
        route = _ROUTES.get(label, Route.VISION)
        if (elapsed > self._route_timeout or confidence < self._threshold
                or (route in _ACTION_ROUTES and (target != "macos" or veto >= _VETO_THRESHOLD))):
            route = Route.VISION
        print(f"[OneJev route] intent={label} confidence={confidence:.3f} veto={veto:.3f} "
              f"ms={elapsed*1000:.1f} route={route}", flush=True)
        return route

    async def ready_for_partial(self, text: str, *, target: str) -> bool:
        if not text.strip() or len(text) > 180:
            return False
        return await self._confirm(
            "partial", "A complete read-only question about visible screen content. "
            "No action, negation, missing detail, future step or standalone knowledge question.", utterance=text,
        )

    async def answer_complete(self, text: str, answer: str) -> bool:
        if not text.strip() or not answer.strip() or len(answer) > 600 or len(text) > 180:
            return False
        return await self._confirm(
            "finish", "A single read-only question has been directly answered. "
            "No unfinished request, action, future watch, clarification or further step is needed.",
            question=text, answer=answer,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
