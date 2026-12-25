"""Loopback-only OneJev scoring. The harness, not the model, owns the action allowlist."""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from enum import StrEnum

import httpx

from ..config import AgentConfig
from ..types import ScreenFrame


class Relation(StrEnum):
    IGNORE = "ignore"
    CONTINUE = "continue"
    CORRECT = "correct"
    CANCEL = "cancel"
    NEW_TASK = "new_task"
    UNCERTAIN = "uncertain"


class Route(StrEnum):
    VISION = "vision"
    TEXT = "text"
    PAGE_UP = "pageup"
    PAGE_DOWN = "pagedown"
    CLEAR = "clear"
    CLOCK = "clock"
    DATE = "date"
    BROWSER = "browser"


@dataclass(frozen=True)
class Decision:
    relation: Relation
    route: Route = Route.VISION
    confidence: float = 0.0
    reason: str = ""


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


# Score the route in the same request as the relation, but only consume it
# for a complete new task. A denied action must not fall through to vision.
_TASKS = {
    "browser": "单独打开默认浏览器，没有其他要求。",
    "pageup": "只向上滚动一屏。",
    "pagedown": "只向下滚动一屏。",
    "clear": "只清除助手绘制的临时标记或画笔。",
    "clock": "只问当前时间。",
    "date": "只问今天日期或星期。",
    "text": "独立知识问答、解释或翻译，无需看屏幕。",
    "vision": "查看屏幕、指定应用、访问网站、点击、查资料、搜索或任何多步骤请求。",
    "ignore": "旁人聊天、转述、举例、问候，无需助手回应。",
    "uncertain": "半句话、含糊、指代不清、禁止操作、暂停或改口未说完。",
}
_RELATIONS = {
    "cancel": "停止、取消、结束正在做的事。",
    "continue": "继续做、增加要求、限制范围或回答问题。",
    "correct": "不是原来的，要换成别的，纠正、改为新的目标或做法。",
    "new_task": "换成另一件无关的明确任务。",
    "ignore": "和旁人聊天、转述他人的话。",
    "uncertain": "暂停、犹豫、不完整或无法判断。",
}
_BROWSER_PURPOSES = {
    "launch": "Just open the default browser.",
    "lookup": "Use browser to search or visit a site.",
    "app": "Launch named application.",
    "other": "Other, question, hypothetical, negated or incomplete.",
}

_STOP_CHECK = {
    "voice": {
        "type": "choice", "instructions": "Who is issuing the instruction?",
        "criteria": {
            "direct": "Direct command to assistant from current user.",
            "quoted": "Someone else, reported speech, hypothetical, negated or quoted words.",
            "other": "Question, incomplete, advice or unrelated.",
        },
    },
    "stop": {
        "type": "choice", "instructions": "这一句话最终要求助手做什么？",
        "criteria": {
            "stop": "直接命令我停止并取消当前工作。",
            "quote": "描述他人说的话，引用指令，叙述过去。",
            "go": "继续，不要停，或者改做别的事。",
            "other": "其他，疑问，暂停或未说完。",
        },
    },
}

# Per-class (confidence, lead over runner-up) floors. A stop can only
# suppress work; replacing the task also requires an independently valid route.
_RELATION_FLOORS = {
    "continue": (.55, .35),
    "correct": (.70, .45),
    "ignore": (.60, .35),
    "new_task": (.65, .40),
}


def _questions(active: bool) -> dict:
    questions = {
        "intent": {
            "type": "choice",
            "instructions": "只判断最新发言的最终意图。带后续要求的操作属于多步骤任务。",
            "criteria": _TASKS,
        },
        "block": {
            "type": "noul",
            "instructions": "最新发言是否不应该交给助手执行？",
            "criteria": {
                "true": "否定、改口、未说完、指代不明、闲聊、假设、转述或引用。",
                "false": "直接向助手提出的完整明确请求或问题。",
            },
        },
        "veto": {
            "type": "noul",
            "instructions": "是否禁止直接执行单步快捷操作？",
            "criteria": {
                "true": "否定、提问、假设、举例、指定软件、网址、附加内容、多步或多页。",
                "false": "直接要求单次滚动、清除标注或单独打开默认浏览器。",
            },
        },
        "purpose": {
            "type": "choice",
            "instructions": "What is the final purpose of the request?",
            "criteria": _BROWSER_PURPOSES,
        },
    }
    if active:
        questions["relation"] = {
            "type": "choice",
            "instructions": "用户现在表达的意图是什么？相对于助手的当前工作，选择最贴切的分类。",
            "criteria": _RELATIONS,
        }
    return questions


def _score(value: object) -> float:
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Invalid OneJev score")
    return float(value)


def _choice(result: dict, options: dict) -> tuple[str, float, float]:
    label = result["choice"]
    confidence = _score(result["confidence"])
    probs = result["probabilities"]
    if (result["type"] != "choice" or label not in options
            or not isinstance(probs, dict) or probs.keys() != options.keys()
            or abs(sum(_score(p) for p in probs.values()) - 1) > 1e-5
            or probs[label] != max(probs.values()) or probs[label] < confidence):
        raise ValueError("Invalid OneJev choice")
    return label, confidence, probs[label] - max(p for k, p in probs.items() if k != label)


def _noul(result: dict) -> float:
    if result["type"] != "noul":
        raise ValueError("Invalid OneJev noul")
    return _score(result["noul"])


class OneJevGate:
    def __init__(self, cfg: AgentConfig) -> None:
        self._url = f"http://127.0.0.1:{cfg.onejev_port}/v1/systemone"
        self._timeout = cfg.onejev_timeout_s
        self._route_timeout = cfg.onejev_route_timeout_s
        # Four or five qev branches, vs two in the legacy route().
        self._interaction_timeout = cfg.onejev_interaction_timeout_s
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
            label, confidence, _ = _choice(answers["route"], _INTENTS)
            veto = _noul(answers["veto"])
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

    async def decide(self, text: str, *, target: str, goal: str = "", question: str = "",
                     ptt: bool = False) -> Decision:
        """Classify a final transcript locally. Only NEW_TASK carries a usable route."""
        if (not all(isinstance(s, str) and len(s) <= 2048 for s in (text, goal, question))
                or not text.strip()):
            return Decision(Relation.UNCERTAIN, reason="invalid_input")
        goal, question = goal.strip(), question.strip()
        state = {}
        if goal:
            state["current_task"] = goal
        if question:
            state["assistant_question"] = question
        if ptt:
            state["input"] = "push-to-talk"
        state["utterance"] = text
        questions = _questions(bool(goal or question))
        start = time.monotonic()
        try:
            answers = await self._request(
                {"state": state, "questions": questions}, images=0, timeout=self._interaction_timeout,
            )
            label, score, margin = _choice(answers["intent"], _TASKS)
            purpose, purpose_score, lead = _choice(answers["purpose"], _BROWSER_PURPOSES)
            block = _noul(answers["block"])
            veto = _noul(answers["veto"])
            follow_up = _choice(answers["relation"], _RELATIONS) if "relation" in questions else None
            # The first classifier can mistake reported speech for a cancellation.
            # Dispatch is already frozen. Only discard the task for a direct stop.
            stop_candidate = follow_up and follow_up[0] == "cancel"
            check_speaker = label in {"clock", "date"} and .10 <= block < .30 and score >= self._threshold
            if stop_candidate or check_speaker:
                remaining = self._interaction_timeout - (time.monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError
                check = await self._request({"state": {"utterance": text}, "questions": _STOP_CHECK},
                                            images=0, timeout=remaining)
                speaker, direct, _ = _choice(check["voice"], _STOP_CHECK["voice"]["criteria"])
                intent, stop, _ = _choice(check["stop"], _STOP_CHECK["stop"]["criteria"])
                if time.monotonic() - start > self._interaction_timeout:
                    raise TimeoutError
                if stop_candidate:
                    if speaker == "direct" and direct >= .45 and intent == "stop" and stop >= .65:
                        return Decision(Relation.CANCEL, confidence=min(direct, stop), reason="cancel")
                    return Decision(Relation.UNCERTAIN, reason="stop_unconfirmed")
                if speaker != "direct" or direct < .45:
                    return Decision(Relation.UNCERTAIN, reason="blocked")
            if time.monotonic() - start > self._interaction_timeout:
                raise TimeoutError
        except (TimeoutError, httpx.TimeoutException):
            return Decision(Relation.UNCERTAIN, reason="timeout")
        except Exception:
            # Never forward a failed local decision. asyncio cancellation propagates.
            return Decision(Relation.UNCERTAIN, reason="invalid_response")
        if follow_up:
            relation, strength, gap = follow_up
            floor, min_gap = _RELATION_FLOORS.get(relation, (1, 1))
            if question and relation == "continue":
                floor, min_gap = .42, .28
            # A constraint can be an incomplete *standalone* task and still be a
            # clear follow-up. Only treat a confident conflicting label as a veto.
            if (strength < floor or gap < min_gap or relation == "uncertain"
                    or (relation in {"continue", "correct"} and (
                        block >= .70 or label == "ignore" or (label == "uncertain" and score >= .80)
                    ))):
                return Decision(Relation.UNCERTAIN, confidence=strength, reason="ambiguous_relation")
            if relation != "new_task":
                return Decision(Relation(relation), confidence=strength, reason=relation)
        if label == "ignore" and score >= .50 and margin >= .30:
            return Decision(Relation.IGNORE, confidence=score, reason=label)
        if block >= .30:
            return Decision(Relation.UNCERTAIN, confidence=score, reason="blocked")
        # A confident search is a whole desktop task, never just a browser launch.
        if (label == "browser" and score >= .55 and purpose == "lookup"
                and purpose_score >= self._threshold and lead >= .70 and block < .15):
            return Decision(Relation.NEW_TASK, Route.VISION, purpose_score, "lookup")
        if score < self._threshold or margin < .50:
            return Decision(Relation.UNCERTAIN, confidence=score, reason="low_confidence")
        if label in {"ignore", "uncertain"}:
            return Decision(Relation(label), confidence=score, reason=label)
        route = Route(label)
        if route == Route.BROWSER and (target != "macos" or veto >= _VETO_THRESHOLD
                                      or score < .95 or purpose != "launch" or purpose_score < .45 or lead < .20):
            return Decision(Relation.UNCERTAIN, confidence=score, reason="browser_veto")
        if route in _ACTION_ROUTES and (target != "macos" or veto >= .45):
            return Decision(Relation.UNCERTAIN, confidence=score, reason="veto")
        return Decision(Relation.NEW_TASK, route, score, label)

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
