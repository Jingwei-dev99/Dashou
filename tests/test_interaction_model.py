import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from skydive_agent.config import AgentConfig
from skydive_agent.llm.onejev import Decision, OneJevGate, Relation, Route


async def classify(*, text="合成样本", goal="", question="", ptt=False, target="macos",
                   intent="browser", relation="new_task", purpose="launch", block=.01,
                   veto=.01, mutate=None, error=None, voice="direct", stop="stop", calls=1):
    gate = OneJevGate(AgentConfig(onejev_port=18791))
    labels = {"intent": intent, "relation": relation, "purpose": purpose, "voice": voice, "stop": stop}

    async def respond(url, *, json):
        assert url == "http://127.0.0.1:18791/v1/systemone"
        if error:
            raise error
        answers = {}
        for name, spec in json["questions"].items():
            if spec["type"] == "noul":
                answers[name] = {"type": "noul", "noul": {"block": block, "veto": veto}[name]}
            else:
                label = labels[name]
                probs = {k: float(k == label) for k in spec["criteria"]}
                answers[name] = {"type": "choice", "choice": label,
                                 "confidence": .99, "probabilities": probs}
        data = {"answers": answers, "qev": {"media": {"images": 0}}}
        if mutate:
            mutate(data)
        response = Mock()
        response.json.return_value = data
        return response

    gate._client.post = AsyncMock(side_effect=respond)
    try:
        result = await gate.decide(text, target=target, goal=goal, question=question, ptt=ptt)
        if text.strip() and len(text) <= 2048:
            assert gate._client.post.await_count == calls
            payload = gate._client.post.await_args_list[0].kwargs["json"]
            assert set(payload) == {"state", "questions"}
            assert ("relation" in payload["questions"]) == bool(goal or question)
            assert payload["state"]["utterance"] == text
            assert payload["state"].get("current_task", "") == goal
            assert payload["state"].get("assistant_question", "") == question
            assert ("input" in payload["state"]) == ptt
        else:
            gate._client.post.assert_not_awaited()
        return result
    finally:
        await gate.aclose()


@pytest.mark.parametrize("route", list(Route))
def test_complete_request_uses_one_local_call(route):
    result = asyncio.run(classify(intent=route.value))
    assert result == Decision(Relation.NEW_TASK, route, .99, route.value)


@pytest.mark.parametrize("relation", list(Relation))
def test_context_handles_all_relations(relation):
    result = asyncio.run(classify(goal="查资料", question="仅看中文？", relation=relation.value,
                                  calls=2 if relation == Relation.CANCEL else 1,
                                  stop="stop" if relation == Relation.CANCEL else "other",
                                  ptt=True, block=.99 if relation == Relation.CANCEL else .01))
    assert result.relation == relation
    if relation != Relation.NEW_TASK:
        assert result.route == Route.VISION


def test_search_is_not_a_browser_shortcut():
    result = asyncio.run(classify(purpose="lookup", veto=.85))
    assert result.relation == Relation.NEW_TASK and result.route == Route.VISION


@pytest.mark.parametrize("kwargs", [
    {"text": ""}, {"text": "x" * 2049}, {"target": "android"}, {"veto": .31},
    {"purpose": "app"}, {"purpose": "other"}, {"block": .9, "ptt": True},
    {"intent": "text", "block": .9}, {"intent": "vision", "block": .9},
    {"goal": "查资料", "relation": "correct", "intent": "uncertain"},
    {"question": "只看中文吗？", "relation": "continue", "block": .95},
    {"error": TimeoutError()}, {"error": RuntimeError()}, {"block": False},
    {"veto": float("nan")}, {"mutate": lambda d: d["qev"]["media"].update(images=1)},
    {"mutate": lambda d: d["answers"].pop("purpose")},
    {"mutate": lambda d: d["answers"]["intent"].update(confidence=.6)},
    {"mutate": lambda d: d["answers"]["intent"].update(choice="other")},
    {"mutate": lambda d: d["answers"]["intent"]["probabilities"].update(browser=.1)},
    {"mutate": lambda d: d["answers"]["veto"].update(type="choice")},
])
def test_invalid_ambiguous_or_vetoed_never_dispatch(kwargs):
    assert asyncio.run(classify(**kwargs)).relation == Relation.UNCERTAIN


def test_cancelled_inference_does_not_return_a_decision():
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(classify(error=asyncio.CancelledError()))


@pytest.mark.parametrize("voice,stop", [("quoted", "stop"), ("direct", "go"), ("direct", "quote")])
def test_ambiguous_stop_freezes_without_destroying_task(voice, stop):
    result = asyncio.run(classify(goal="在查资料", relation="cancel", voice=voice, stop=stop, calls=2))
    assert result.relation == Relation.UNCERTAIN and result.reason == "stop_unconfirmed"


def test_uncertain_task_is_not_destroyed_and_indirect_clock_request_is_blocked():
    result = asyncio.run(classify(goal="查资料", relation="uncertain"))
    assert result.relation == Relation.UNCERTAIN
    result = asyncio.run(classify(intent="clock", block=.16, voice="other", stop="quote", calls=2))
    assert result.relation == Relation.UNCERTAIN
