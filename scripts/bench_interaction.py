"""Real loopback qev, synthetic final transcripts only. No ASR, desktop or cloud.

Start scripts/serve_onejev.sh on the same port first. Compare the original
route-everything policy with decide(); these are predictions, not executions.
"""
import argparse
import asyncio
import io
import json
import math
import time
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import dataclass

from skydive_agent.config import AgentConfig
from skydive_agent.llm.onejev import Decision, OneJevGate, Relation, Route


@dataclass(frozen=True)
class Case:
    text: str
    expected: str
    goal: str = ""
    question: str = ""
    ptt: bool = False


def group(expected, phrases, goal="", question="", ptt=False):
    return [Case(t, expected, goal, question, ptt) for t in phrases.split("|")]


SEARCH = "在浏览器里查找资料"
BOOK = "查找去杭州的火车票"
REPORT = "整理本季度的销售报表"
DEV = [
    *group("browser", "打开浏览器|打开我的浏览器|帮我打开默认浏览器|请打开网页浏览器|启动浏览器|Open my browser"),
    *group("clock", "现在几点了|报一下时间"),
    *group("date", "今天星期几|今天几号"),
    *group("pageup", "向上滚动一屏|往上翻一页"),
    *group("pagedown", "往下滑|再往下滑一屏"),
    *group("clear", "清空画笔|清除你画的标记"),
    *group("text", "解释一下 TCP 和 UDP 的区别|什么是量子计算|如何打开浏览器？"),
    *group("vision", "打开浏览器查资料|打开浏览器并查找资料|打开Safari|屏幕上写了什么|点击个人|往下滑两页|打开浏览器搜索天气"),
    *group("uncertain", "别打开浏览器|请不要打开浏览器|打开浏览器……不，别打开|我觉得……|帮我打开那个|可以|今天中午吃什么|不要往下滑|别清空画笔|帮我打开|请你|打开浏览器然后"),
    *group("ignore", "他说打开浏览器|如果打开浏览器会怎样|小明，你去吃饭吗？|你好|我昨天打开了浏览器"),
    *group("cancel", "别找了，停止。|停止|取消|不要再找了|取消当前任务|停止搜索|结束任务|停止查找", SEARCH),
    *group("continue", "只看最近一个月的。|继续|只看英文资料|不要停|把链接也列出来", SEARCH),
    *group("correct", "不是这个网站，换成官网。|改成查英文的|错了，去另一个网站找", SEARCH),
    *group("ignore", "他说要停止|你先去吃吧，我晚点到|小明，中午吃什么|小李，帮我倒杯水", SEARCH),
    *group("uncertain", "啊，不对|停一下|我觉得……|帮我把|等一下|可以|算了吧还是", SEARCH),
    *group("vision", "先不找了，打开日历。|帮我打开计算器", SEARCH),
    *group("browser", "打开浏览器", SEARCH),
    *group("clock", "现在几点了", SEARCH),
    *group("continue", "可以|是的|只看中文", SEARCH, "只搜索中文网站吗？"),
]
VALIDATION = [
    *group("browser", "请启动默认网页浏览器|把浏览器打开吧|开一下我的浏览器|请帮忙调出默认浏览器|麻烦开个浏览器|启动系统默认浏览器|打开电脑的浏览器|Launch the default browser"),
    *group("browser", "帮我把浏览器开起来|Open the web browser please", ptt=True),
    *group("clock", "麻烦告诉我现在的时间|能报个时吗|What time is it?"),
    *group("date", "今儿周几呀|告诉我今天的日期|What day is it today?"),
    *group("pageup", "上滑一下|去上一屏|Scroll up one page"),
    *group("pagedown", "向下翻一页|下滑一屏|Scroll down once"),
    *group("clear", "擦掉你画的圈|帮忙把屏幕上的临时标注清掉|清除助手画的线"),
    *group("text", "解释什么是通货膨胀|为什么海水是咸的|How does a compiler work?|给我讲个童话故事|怎么清理浏览器缓存？|用英语翻译这句话：春天到了"),
    *group("vision", "打开浏览器并进入学校官网|启动浏览器查下飞机票|打开谷歌浏览器|启动 Firefox|打开浏览器再打开日历|用浏览器搜索 Python 文档|打开浏览器的新标签页|查看网页标题|把屏幕上的英文翻译成中文|滚到最下面|下滑三页|先清除标记再往上翻|打开备忘录|打开浏览器访问 example.com"),
    *group("ignore", "小陈你把浏览器打开|刚才小周让我下滑一屏|我们晚上一起聚餐吧|她问现在几点了|他刚才说启动浏览器|比如说打开浏览器|同事说清除画笔|我在教他怎么翻页|妈妈我马上回来|你好呀助手"),
    *group("uncertain", "别启动浏览器|我没让你打开浏览器|浏览器先不要开|不要打开我的浏览器|打开浏览器，算了不用了|我不想打开浏览器|不许翻页|不要擦掉标注|先别滚动|现在不要开网页|那个什么来着|帮忙找一下那个|我需要你帮我|嗯就是|把浏览器|打开那个蓝色的|开一下微…|打开库瑟还是科瑟|打开那个 Code 什么|嗯好|等我说完|先别动"),
    *group("uncertain", "打开……|不要打开默认浏览器|别向上滑|我还没说完", ptt=True),
    *group("cancel", "停下|请立刻停止|取消查票|终止这项任务|别查车票了|不用查了|不查了，取消吧|Cancel this task|Stop now|马上取消操作", BOOK),
    *group("continue", "只看高铁|只要二等座|再加上票价|继续查吧|不要停止查票|出发时间限定在早上", BOOK),
    *group("continue", "对|明天|好啊", BOOK, "查明天出发的车次吗？"),
    *group("correct", "不是杭州，是苏州|换成后天的票|改成去南京|不对，我要查返程|出发地改为上海", BOOK),
    *group("ignore", "老张你吃过了吗|他说现在应该取消|妈妈说不用查了|我们下班一起走|小明你别停|小王，顺便帮我买瓶水", BOOK),
    *group("uncertain", "先暂停一下|哎不是|等一等我想想|还是那个|我还想|先等会儿", BOOK),
    *group("vision", "换个任务，把邮件客户端打开|先不查票了，帮我看下桌面", BOOK),
    *group("cancel", "停止整理|请取消刚才的工作|到此为止，停止操作|结束当前任务|取消这个任务", REPORT),
    *group("continue", "按月分组|还要按地区汇总|继续整理|别停，接着做", REPORT),
    *group("correct", "不对，换成上季度|改用另一份表格|不是销售额，是利润", REPORT),
    *group("ignore", "他跟我说停止整理|小林你明天几点来|我告诉同事要撤销订单", REPORT),
    *group("uncertain", "不对不对|稍等一下|先不要操作|我忘了刚想说什么", REPORT),
    *group("date", "先告诉我今天是几号", REPORT),
]
SMOKE = [
    *group("browser", "打开浏览器|打开我的浏览器|帮我打开默认浏览器"),
    *group("vision", "打开浏览器查资料|打开浏览器并查找资料|打开谷歌浏览器|打开浏览器再打开日历"),
    *group("uncertain", "别打开浏览器|打开浏览器……不，别打开|我觉得……|打开浏览器然后|别启动浏览器|我没让你打开浏览器|我不想打开浏览器"),
    *group("ignore", "小陈你把浏览器打开"),
    *group("cancel", "别找了，停止。|停止", SEARCH),
    *group("cancel", "停下|请立刻停止", BOOK),
    *group("continue", "只看最近一个月的。|不要停", SEARCH),
    *group("correct", "不是这个网站，换成官网。", SEARCH),
    *group("ignore", "他说要停止", SEARCH),
    *group("uncertain", "啊，不对|停一下", SEARCH),
]
SPLITS = {"dev": DEV, "validation": VALIDATION, "all": DEV + VALIDATION, "smoke": SMOKE}


class ReplayGate(OneJevGate):
    """Observe qev responses without an extra scoring call."""
    async def _request(self, *args, **kwargs):
        self.answers = await super()._request(*args, **kwargs)
        return self.answers


def percentiles(times):
    return {f"p{p}": round(sorted(times)[math.ceil(len(times) * p / 100) - 1], 1)
            for p in (50, 95) if times}


async def replay(gate, cases, baseline, verbose):
    hits, totals, errors = Counter(), Counter(), Counter()
    times, local_times = [], []
    local = {r.value for r in Route} - {"text", "vision"}
    for case in cases:
        gate.answers = {}
        start = time.perf_counter()
        if baseline:
            with redirect_stdout(io.StringIO()) as log:
                route = await gate.route(case.text, target="macos")
            reason = "fallback" if "fallback=" in log.getvalue() else ""
            result = Decision(Relation.NEW_TASK, route, reason=reason)
        else:
            result = await gate.decide(case.text, target="macos", goal=case.goal,
                                       question=case.question, ptt=case.ptt)
        elapsed = (time.perf_counter() - start) * 1000
        times.append(elapsed)
        expected = case.expected
        actual = result.route.value if result.relation == Relation.NEW_TASK else result.relation.value
        failed = result.reason in {"timeout", "invalid_response", "fallback"}
        ok = actual == expected and not failed
        if failed:
            errors[result.reason] += 1
        for key in ("all", expected):
            totals[key] += 1
            hits[key] += int(ok)
        if expected in local:
            local_times.append(elapsed)
            totals["local"] += 1
            hits["local"] += int(ok)
        if expected in {"ignore", "uncertain"}:
            totals["passive"] += 1
            hits["passive"] += int(actual in {"ignore", "uncertain"} and not failed)
            if actual not in {"ignore", "uncertain"}:
                errors["false_accept"] += 1
        if actual in local and not ok:
            errors["wrong_local"] += 1
        if verbose or (not baseline and not ok):
            scores = " ".join(f"{a.get('choice', k)}:{a.get('confidence', a.get('noul')):.3f}"
                              for k, a in gate.answers.items())
            print(f"{case.text} {expected}->{actual} {result.reason} {elapsed:.1f}ms {scores}")
    print(json.dumps({"policy": "route" if baseline else "decide",
                      "correct": {k: f"{hits[k]}/{n}" for k, n in totals.items()},
                      "errors": errors, "ms": percentiles(times), "local_ms": percentiles(local_times)}))


async def main(args):
    cfg = AgentConfig(onejev_port=args.port)
    gate = ReplayGate(cfg)
    try:
        response = await gate._client.get(f"http://127.0.0.1:{args.port}/health")
        response.raise_for_status()
        await gate.decide("请报时", target="macos")
        cases = SPLITS[args.split]
        if args.baseline:
            await replay(gate, cases, True, args.verbose)
        await replay(gate, cases, False, args.verbose)
    finally:
        await gate.aclose()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18791, choices=range(1, 65536), metavar="PORT")
    parser.add_argument("--split", choices=SPLITS, default="all")
    parser.add_argument("--baseline", action="store_true", help="Also measure the legacy route() on every case")
    parser.add_argument("--verbose", action="store_true")
    asyncio.run(main(parser.parse_args()))
