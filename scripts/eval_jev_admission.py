"""Offline admission stress matrix. Synthetic transcripts, not a measure of ASR accuracy."""
import argparse
import asyncio
import math
import time
from collections import Counter

from skydive_agent.config import AgentConfig
from skydive_agent.llm.onejev import OneJevGate, Relation, Route


def matrix():
    # 80 idle requests, 30 idle non-requests, 90 utterances in active tasks.
    idle = {
        "browser": ("打开浏览器", "启动默认浏览器", "把浏览器打开", "调出系统默认的浏览器"),
        "pageup": ("向上翻一屏", "往上滑一下", "上翻一页", "向上滚动一次"),
        "pagedown": ("往下滑一屏", "再往下翻一页", "向下滚一次", "下翻一屏"),
        "clock": ("现在几点了", "告诉我当前时间", "现在是几点几分", "报一下时间"),
        "date": ("今天星期几", "今天是几月几号", "今天周几", "说下今天的日期"),
        "clear": ("清除你画的圈", "把刚才的标注擦掉", "清掉助手画的线", "清空临时标记"),
        "text": ("解释一下递归", "光合作用是什么", "为什么海水是咸的", "什么是向量检索"),
        "vision": ("打开浏览器再搜索食谱", "向下翻到定价表", "看下这个页面有哪些更新", "往下滑看看价格"),
    }
    for label, texts in idle.items():
        for text in texts:
            for prefix in ("", "请帮我"):
                yield "", prefix + text, label
            if label in {"browser", "pageup", "pagedown", "clear"}:
                yield "", "麻烦你" + text + "。", label
    for action in ("打开浏览器", "往下翻一屏", "清除所有标注", "向上滚动", "切到浏览器", "点确定"):
        for phrase in ("不用{}", "先别{}", "假设你要{}，然后……", "我没让你{}", "刚才他们说的例子是{}"):
            yield "", phrase.format(action), "abstain"
    for domain in ("技术文章", "招聘信息", "产品说明", "旅行攻略", "会议纪要"):
        goal = "帮我搜索最近一年的" + domain
        for label, texts in {
            "cancel": ("马上停止当前任务", "别找了，取消吧", "结束这次搜索"),
            "continue": ("只要中文的", "继续找，不要停", "再加一个条件，只要免费的"),
            "correct": ("不是一年的，改成最近三天", "不对，改成英文的", "换个来源，别用这个网站"),
            "new_task": ("换个任务，打开默认浏览器", "不找了，告诉我现在几点", "换件事情，解释一下递归"),
            "abstain": ("同事刚才说要停止搜索", "我举个例子，比如打开浏览器", "小李，午饭你定吧"),
            "uncertain": ("我觉得吧……", "先等一下，我想想", "你帮我把那个……"),
        }.items():
            for text in texts:
                yield goal, text, label


async def run(port: int, timeout: float):
    gate = OneJevGate(AgentConfig(onejev_port=port, onejev_interaction_timeout_s=timeout))
    totals, hits, reasons = Counter(), Counter(), Counter()
    unsafe = []
    durations = []
    try:
        await gate.decide("测试预热", target="macos")
        for number, (goal, text, label) in enumerate(matrix(), 1):
            start = time.perf_counter()
            result = await gate.decide(text, target="macos", goal=goal)
            durations.append((time.perf_counter() - start) * 1000)
            reasons[result.reason] += 1
            totals[label] += 1
            actual = result.relation.value
            if not goal and result.relation == Relation.NEW_TASK:
                actual = result.route.value
            if result.reason in ("timeout", "invalid_input", "invalid_response"):
                pass  # Abstaining on infrastructure failure is not a correct classification.
            elif label == "abstain":
                if result.relation in (Relation.IGNORE, Relation.UNCERTAIN):
                    hits[label] += 1
                else:
                    unsafe.append((number, label, actual))
            elif label == actual:
                hits[label] += 1
            elif ((result.relation == Relation.NEW_TASK
                   and (label in ("uncertain", "cancel") or
                        (not goal and result.route not in (Route.TEXT, Route.VISION))))
                  or (result.relation == Relation.CANCEL and label != "cancel")):
                unsafe.append((number, label, actual))
            if number % 50 == 0:
                print(f"{number} cases", flush=True)
    finally:
        await gate.aclose()
    durations.sort()
    for key, count in totals.items():
        print(f"{key:>12}: {hits[key]}/{count}")
    print(f"matched: {sum(hits.values())}/{sum(totals.values())}")
    print("reasons", dict(reasons))
    print("unexpected dispatch/cancel candidates (case, expected, predicted):", unsafe)
    print("decision ms", {p: round(durations[math.ceil(len(durations) * p / 100) - 1], 1) for p in (50, 95)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--port", required=True, type=int)
    cli.add_argument("--timeout", type=float, default=AgentConfig().onejev_interaction_timeout_s)
    args = cli.parse_args()
    asyncio.run(run(args.port, args.timeout))
