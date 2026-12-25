"""Session-local voice admission. Never treat an unclassified utterance as a new goal."""
from __future__ import annotations

import asyncio
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..llm.onejev import Decision, Relation, Route
from ..llm.request_metrics import count_requests

if TYPE_CHECKING:
    from .skydive_session import SkydiveAppSession


def _front_app() -> int | None:
    if sys.platform == "darwin":
        try:
            from AppKit import NSWorkspace
            return int(NSWorkspace.sharedWorkspace().frontmostApplication().processIdentifier())
        except Exception:
            return None
    return None


@dataclass(frozen=True)
class TurnContext:
    text: str
    ptt: bool
    generation: int
    revision: int
    task_id: str | None
    goal: str
    question: str
    target: str
    front_app: int | None


@dataclass(frozen=True)
class Candidate:
    context: TurnContext
    decision: Decision
    elapsed_ms: float


class VoiceInteraction:
    def __init__(self, session: SkydiveAppSession):
        self.session = session
        self.rt = session.runtime
        self.serial = 0
        self.held = False
        self._paused = False
        self._app = None
        self._frame = None
        self._question = ""
        self._question_at = 0.0
        self._reports: set[asyncio.Task] = set()
        self._timing: tuple[int, float] | None = None

    @property
    def mode(self) -> str:
        return self.rt.cfg.agent.interaction_mode if self.rt.router is not None else "off"

    def remember_reply(self, text: str) -> None:
        self._question = text[-200:] if text.endswith(("?", "？")) else ""
        self._question_at = time.monotonic()

    def first_dispatch(self) -> None:
        if self._timing is not None:
            uid, speech_end = self._timing
            self._timing = None
            print(f"[Interaction latency] utterance_id={uid} "
                  f"speech_to_executor_ms={(time.monotonic() - speech_end) * 1000:.1f}", flush=True)

    def pause(self) -> None:
        if not self._paused and not self.rt.is_idle:
            self._app = _front_app()
            self._frame = self.session.latest_app_frame
            self._paused = True
        self.rt.set_soft_pause(True)

    def _changed(self) -> bool:
        if not self._paused or self.rt.is_idle:
            return False
        latest = self.session.latest_app_frame
        if self._app != _front_app():
            return True
        if self._frame is None or latest is None:
            return not self.rt.cfg.agent.dry_run
        return (self._frame.width != latest.width or self._frame.height != latest.height
                or self.rt._visual_diff_ratio(self._frame.jpeg_bytes, latest.jpeg_bytes) >= 0.015)

    def clear(self) -> None:
        self._paused = self.held = False
        self._frame = self._app = None
        self._question = ""
        self._timing = None

    def release_if_safe(self) -> None:
        if not self.held and not self.session._asr_in_flight and not self.rt.vad.in_speech:
            self._paused = False
            self._frame = self._app = None
            self.rt.set_soft_pause(False)

    def _context(self, text: str, ptt: bool) -> TurnContext:
        question = self._question if time.monotonic() - self._question_at < 30 else ""
        goal = self.rt._current_goal if self.rt._state == "running" else ""
        return TurnContext(text, ptt, self.session._speech_cancel_gen, self.rt.revision,
                           self.session._active_task_id, (goal or "")[-400:], question,
                           self.session._resolved_target(), _front_app())

    async def classify(self, text: str, ptt: bool = False) -> Candidate:
        return await self._predict(self._context(text, ptt))

    async def _predict(self, context: TurnContext) -> Candidate:
        start = time.monotonic()
        cfg = self.rt.cfg.agent
        try:
            decision = await asyncio.wait_for(
                self.rt.router.decide(context.text, target=context.target, goal=context.goal,
                                      question=context.question, ptt=context.ptt),
                timeout=cfg.onejev_interaction_timeout_s + 0.1,
            )
        except Exception as exc:
            decision = Decision(Relation.UNCERTAIN, reason=type(exc).__name__)
        return Candidate(context, decision, (time.monotonic() - start) * 1000)

    async def _report(self, data: dict) -> None:
        print("[Interaction] " + " ".join(f"{k}={v}" for k, v in data.items()), flush=True)
        await self.session.emit("interaction.decision", **data)

    def _metrics(self, uid: int, requests: int, images: int) -> None:
        print(f"[Interaction HTTP] utterance_id={uid} requests={requests} images={images}", flush=True)

        async def report():
            try:
                await self.session.emit("interaction.metrics", utterance_id=uid, requests=requests, images=images)
            except (OSError, RuntimeError):
                pass  # The socket may close before the last usage update.

        task = asyncio.create_task(report())
        self._reports.add(task)
        task.add_done_callback(self._reports.discard)

    async def close(self) -> None:
        for task in self._reports:
            task.cancel()
        await asyncio.gather(*self._reports, return_exceptions=True)

    async def _skip_turn(self) -> str:
        # Listening stays live. Only a fresh, accepted instruction may replace
        # suspended work; silence or an unrelated remark must not unlock it.
        self.held = not self.rt.is_idle
        if self.held:
            self.pause()
        await self.session.set_label("Listening" if self.session.live_on else "Idle")
        return "paused" if self.held else "ignored"

    async def recognition_unavailable(self) -> None:
        self.serial += 1
        outcome = await self._skip_turn()
        await self._report(dict(utterance_id=self.serial, mode=self.mode, relation="uncertain",
                                route="none", reason="unavailable", outcome=outcome))

    async def handle(self, text: str, asr_ms: float, *, ptt: bool, preview: Candidate | None,
                     speech_end: float | None = None) -> None:
        app, rt = self.session, self.rt
        self.serial += 1
        uid = self.serial
        mode = self.mode
        context = self._context(text, ptt)
        requests = images = 0

        def on_request(attempts: int, count: int) -> None:
            nonlocal requests, images
            requests, images = attempts, count
            self._metrics(uid, attempts, count)

        if mode == "shadow":
            # Start the original turn first. Observe the pre-dispatch context without
            # putting a second local inference on its critical path.
            await app.emit("live.transcript", role="user", text=text, final=True)
            app._pending_asr_elapsed_ms = asr_ms
            with count_requests(on_request):
                await app._start_task(text, source="voice")
        reused = preview is not None and preview.context == context
        if preview is None or not reused:
            preview = await self._predict(context)
        if preview.context.generation != app._speech_cancel_gen or self.mode != mode:
            return
        decision = preview.decision
        if mode == "enforce" and preview.context != self._context(text, ptt):
            decision = Decision(Relation.UNCERTAIN, reason="state_changed")
        relation, route = decision.relation, decision.route
        reported_route = route.value if relation == Relation.NEW_TASK else "none"
        reason = decision.reason
        with count_requests(on_request):
            if mode == "shadow":
                outcome = "observed"
            elif relation == Relation.CANCEL:
                self.clear()
                app._watch_paused_by_escape = True
                await rt.stop_current(reason="user_stop")
                outcome = "cancelled"
            elif relation == Relation.IGNORE:
                outcome = "ignored"
                if self._changed() or self.held:
                    outcome, reason = "paused", "resume_check"
            elif relation in (Relation.CONTINUE, Relation.CORRECT):
                previous_route = rt.current_route
                if await rt.revise_goal(text, correction=relation == Relation.CORRECT):
                    self.clear()
                    outcome = "updated"
                    if previous_route is not None:
                        reported_route = previous_route.value
                    if app._active_task_id:
                        rec = app._tasks[app._active_task_id]
                        rec["revision"] = rt.revision
                        await app.emit("task.updated", **rec)
                else:
                    outcome, reason = "paused", "no_stable_goal"
            elif relation == Relation.NEW_TASK:
                if route == Route.BROWSER and (not rt.cfg.agent.interaction_browser or app._resolved_target() != "macos"):
                    outcome, reason = "paused", "browser_disabled"
                elif rt.pending_action_id is not None:
                    outcome, reason = "paused", "awaiting_receipt"
                else:
                    self.clear()
                    app._pending_asr_elapsed_ms = asr_ms
                    await app._start_task(text, source="voice", route_override=route)
                    outcome = "started"
            else:
                outcome = "paused"
        if outcome == "paused":
            outcome = await self._skip_turn()
        elif outcome == "ignored":
            await app.set_label("Listening" if rt.is_idle else "Working")
        if outcome in ("started", "updated"):
            if speech_end is not None:
                self._timing = uid, speech_end
            await app.emit("live.transcript", role="user", text=text, final=True)
        await self._report(dict(
            utterance_id=uid, mode=mode, relation=relation.value, reason=reason, revision=rt.revision,
            reused=reused, task_id=app._active_task_id,
            route=reported_route,
            confidence=round(decision.confidence, 3), elapsed_ms=round(preview.elapsed_ms, 1),
            asr_ms=round(asr_ms, 1), outcome=outcome,
        ))
        await app.emit("interaction.metrics", utterance_id=uid, requests=requests, images=images)
