"""The CG Player: speaks the LIVE protocol to CG through a transport (pcsa/cg/transport.py) and maps CG's answers
back.

Nothing in src/ imports this module except decide/load.py, lazily. Per battle a Stream keeps what this CG has been
sent; a CG that restarted (new process, new handle, new Player) gets the whole stream again from battle_start.
Anything CG answers that cannot be placed raises CGError, the runner falls back, and the next `events` message
carries that fallback (Request.history). CG's replies: picks and an order with `notes` (kept in the notes as
"cg"); `{"error"}` for a message it cannot read (the call falls back); a stale seq's error with the order CG gave
before (used, the error noted). Errors about other messages are noted as "cg_errors".
`start` makes CG before any battle and checks its status answer (pcsa/cg/startup.py, and that CG reads the LIVE
contract version pcsa sends). Per battle CG's status is written to the battle's cg-summary.json, with the battle's own
anomalies (pcsa/cg/anomalies.py: CG's count runs on across battles). With lookahead and a scorer, a decision its
search did not answer is logged as `cg_search_failed` (`search_failure`) and counted there (under `model`) and in the
run's summary (`search_failed`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pcsa.cg import anomalies, slots, startup
from pcsa.cg.messages_log import MessageLog
from pcsa.cg.stream import Stream
from pcsa.cg.transport import WALL, CGError, CGTimeout, Transport, TransportFailed, make_transport
from pcsa.common import log
from pcsa.common.config import CGConfig
from pcsa.decide.api import Answer, OwnTeam, Request, TeamPreviewRequest
from pcsa.events.live_ids import VERSION, version_key
from pcsa.live.battle_events import END_RESULTS
from pcsa.live.decision_record import decision_request

MARGIN_S = 0.5  # our answer must be back this long before the runner stops waiting
TAP_RESERVE_S = 2.5  # when the config gives none
ATTEMPTS = 2  # a failed CG is restarted once per call
START_TAG = "cg-start"  # the message log's name for the start-up check


def cg_config(config: Any) -> CGConfig:
    if isinstance(config, CGConfig):
        return config
    agent = getattr(config, "agent", config)
    return agent.cg


class CGPlayer:
    name = "cg"

    def __init__(self, config: Any = None, *, clock=None, run_dir: Path | None = None,
                 transport: Transport | None = None) -> None:  # fmt: skip
        self.cfg = startup.resolved(cg_config(config))
        self.scored = startup.with_scorer(self.cfg)
        degrade = getattr(getattr(config, "agent", config), "degrade", None)
        self.tap_reserve = getattr(degrade, "tap_reserve_s", TAP_RESERVE_S)
        self.clock = clock
        self.transport = transport or make_transport(self.cfg, run_dir)
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.log = MessageLog(run_dir)
        self.streams: dict[str, Stream] = {}
        self.generation: int | None = None
        self.restarts = 0
        self.start_status: dict | None = None
        self.searches: dict[str, dict] = {}  # battle tag -> its scorer searches that failed so far
        self.battles: dict[str, dict] = {}  # battle tag -> its failed scorer searches and its anomalies, at its end
        self.held = anomalies.Held()  # CG's anomalies from earlier battles
        self.written: list[Any] = []  # summaries, when there is no run folder

    def params(self) -> dict:
        out = self.cfg.model_dump()
        return {**out, "start_status": self.start_status} if self.start_status is not None else out

    def start(self) -> dict:
        """Make CG now and check its status answer; CGError, and no battle, when it cannot play."""
        try:
            self._sync()
            reply, _ = self.transport.exchange(
                [dict(startup.STATUS)], lambda r: "status" in r or "error" in r, self.cfg.start_timeout_s,
                self._status_recorder(START_TAG),
            )  # fmt: skip
        except Exception as error:  # a bad player, a missing checkpoint, a contract mismatch
            tail = startup.stderr_tail(getattr(self.transport, "stderr_path", None))
            cause = f" (look first at lookahead's scorer: cg.player_args.scorer, {startup.SCORER_ARGS})"
            message = f"CG did not start{cause if self.scored else ''}: {error}" + (f"\n{tail}" if tail else "")
            self._started(None, [message])
            raise CGError(message) from error
        problems = startup.status_problems(reply, self.cfg) + contract_problems(reply)
        self._started(reply.get("status"), problems)
        if problems:
            raise CGError("CG's start-up check failed: " + "; ".join(problems))
        return reply["status"]

    def _started(self, status: dict | None, problems: list[str]) -> None:
        """The start-up answer, kept for the manifest and the run summary and saved as cg-start.json."""
        self.start_status = {"status": status, "problems": problems}
        self._write(self.run_dir / "cg-start.json" if self.run_dir else None, self.start_status)

    def run_summary(self) -> dict:
        """For the run's summary.json: the start-up check, each battle's counts and the anomalies of all battles; with
        a scorer, the searches that failed in all battles too."""
        total = sum(b.get("anomalies", 0) for b in self.battles.values())
        out = {"start": self.start_status, "battles": self.battles, "anomalies": total}
        if self.scored:
            out["search_failed"] = sum(b.get("search_failed", 0) for b in self.battles.values())
        return {"cg": out}

    # Player ----------------------------------------------------------------------------------------
    def battle_start(self, battle_tag: str, team: OwnTeam) -> None:
        self._stream(battle_tag)

    def teampreview(self, request: TeamPreviewRequest) -> tuple[tuple[int, int, int], dict]:
        timeout = self._budget(request.deadline, self.cfg.preview_timeout_s)
        start = request.events[0] if request.events else None
        stream = self._stream(request.battle_tag)
        if stream.previewed and stream.picks is not None:
            return stream.picks, {"cached": True}  # type: ignore[return-value]
        reply, notes = self._ask(
            request.battle_tag, lambda s: s.preview(start, round(timeout * 1000)),
            lambda r: "picks" in r or _error_about(r, "preview_request"), timeout,
        )  # fmt: skip
        if "picks" not in reply:
            raise CGError(f"CG error: {reply.get('error')}")
        picks = slots.picks_of(reply)
        self._stream(request.battle_tag).picks = picks
        self._watch(request.battle_tag, reply)
        return picks, {**notes, "cg": reply["notes"]} if isinstance(reply.get("notes"), dict) else notes

    def choose_move(self, request: Request) -> Answer:
        stream, seq = self._stream(request.battle_tag), request.request_id
        if seq in stream.answers:  # asked again for the same decision: the same answer, nothing sent
            return self._answer(stream.answers[seq], request, {"cached": True})
        timeout = self._budget(request.deadline)
        live = dict(request.live or decision_request(request, "forced" if request.offer.forced else "action"))
        live["deadline_ms"] = round(timeout * 1000)
        notes: dict = {}
        if stream.picks is not None and request.team.picks is not None and stream.picks != request.team.picks:
            notes["picks_overruled"] = {"cg": list(stream.picks), "brought": list(request.team.picks)}
        if stream.stale(request.events[0] if request.events else None):  # CG gets the battle again from the start
            notes["preview_corrected"] = list(request.events[0].get("opp_preview") or ())
            self._note(request.battle_tag, {"preview_corrected": notes["preview_corrected"]})
            log.warning("cg_preview_corrected", battle=request.battle_tag, preview=notes["preview_corrected"])
            stream = self.streams[request.battle_tag] = Stream(request.battle_tag, brought=stream.brought,
                                                               anomalies=stream.anomalies, found=stream.found)
        if stream.changed(request):
            notes["stream_changed"] = True
            self._note(request.battle_tag, {"stream_changed": seq})
        reply, asked = self._ask(
            request.battle_tag, lambda s: s.decision(request, live),
            lambda r: r.get("seq") == seq or _error_about(r, "decision_request"), timeout,
        )  # fmt: skip
        self._stream(request.battle_tag).answers[seq] = reply
        self._watch(request.battle_tag, reply)
        return self._answer(reply, request, {**notes, **asked})

    def battle_end(self, battle_tag: str, outcome: str, events: tuple = (), history: tuple = ()) -> None:
        """The events after the last decision (the `end` event among them), then battle_end; a CG that restarted
        since gets the whole stream first."""
        stream = self.streams.get(battle_tag)
        if stream is None or not stream.started:
            self.streams.pop(battle_tag, None)
            return
        try:
            self._sync()
            stream = self.streams.pop(battle_tag)
            messages = stream.end(tuple(events), tuple(history), END_RESULTS.get(outcome, "unknown"))
            _, others = self.transport.exchange(messages, None, self.cfg.timeout_s, self._recorder(battle_tag))
        except CGError as error:
            stream = self.streams.pop(battle_tag, None) or stream
            self._note(battle_tag, {"battle_end_failed": str(error)})
            self._battle_summary(battle_tag, {"error": str(error)}, stream)
            return
        if errors := _errors(others):
            self._note(battle_tag, {"cg_errors": errors})
        self._battle_summary(battle_tag, self._status(battle_tag), stream)

    def close(self) -> None:
        self.transport.close()

    # Asking ----------------------------------------------------------------------------------------
    def _ask(self, tag: str, build, wanted, timeout: float) -> tuple[dict, dict]:
        """Send what this CG has not seen and wait for the wanted reply; a broken CG is restarted once and
        gets the whole stream again."""
        began = WALL.now()
        for attempt in range(1, ATTEMPTS + 1):
            left = timeout - (WALL.now() - began)
            try:
                self._sync()
                messages = build(self._stream(tag))
                reply, others = self.transport.exchange(messages, wanted, left, self._recorder(tag))
            except TransportFailed as error:
                self.restarts += 1
                self._note(tag, {"restart": str(error), "attempt": attempt})
                log.warning("cg_restart", battle=tag, reason=str(error))
                self.transport.restart(str(error))
                if attempt == ATTEMPTS or timeout - (WALL.now() - began) <= MARGIN_S:
                    raise
                continue
            except CGTimeout as error:
                self._note(tag, {"timeout": str(error)})
                raise
            ms = round((WALL.now() - began) * 1000, 1)
            asked = {"cg_ms": ms, "sent": len(messages), "dropped_replies": len(others), "attempt": attempt}
            if errors := _errors(others):
                asked["cg_errors"] = errors
                log.warning("cg_error", battle=tag, errors=errors)
            return reply, asked
        raise CGError("unreachable")

    # Watching CG ------------------------------------------------------------------------------------
    def _watch(self, tag: str, reply: dict) -> None:
        """A warning when CG's anomaly count rises over its last reply's (a battle's first reply: over what earlier
        battles left); barred moves logged; a failed scorer search counted."""
        notes = reply.get("notes")
        cg: dict = notes if isinstance(notes, dict) else {}
        stream, count = self._stream(tag), cg.get("anomalies")
        if isinstance(count, int) and not isinstance(count, bool):
            new, stream.anomalies = count - stream.anomalies, count
            if new > 0:
                stream.found += new
                log.warning("cg_anomalies", battle=tag, anomalies=count, new=new, in_battle=stream.found)
                self._note(tag, {"anomalies": count, "new": new})
        if cg.get("screen_offer_barred"):  # listed moves CG bars (Taunt, a Choice lock...): expected, not an anomaly
            log.event("cg_screen_offer_barred", battle=tag, seq=reply.get("seq"), barred=cg["screen_offer_barred"])
        failed = search_failure(cg) if self.scored and "order" in reply and "error" not in reply else None
        if failed is not None:  # lookahead's scorer failed: max damage answered
            log.warning("cg_search_failed", battle=tag, seq=reply.get("seq"), turn=cg.get("turn"), says=failed)
            searches = self.searches.setdefault(tag, {"failed": 0, "reasons": {}})
            searches["failed"] += 1
            searches["reasons"][failed] = searches["reasons"].get(failed, 0) + 1

    def _status(self, tag: str) -> dict:
        try:
            reply, _ = self.transport.exchange([{**startup.STATUS, "battle": tag}], lambda r: "status" in r,
                                               self.cfg.timeout_s, self._status_recorder(tag))  # fmt: skip
        except CGError as error:
            return {"error": str(error)}
        return reply["status"] if isinstance(reply.get("status"), dict) else {"error": str(reply)}

    def _battle_summary(self, tag: str, status: dict, stream: Stream) -> None:
        """The battle's cg-summary.json: with a scorer, the searches that failed and what the notes said (`model`),
        the battle's own anomalies (`listed` from CG's status, None without one) and CG's status after battle_end."""
        searches = self.searches.pop(tag, None) or {"failed": 0, "reasons": {}}
        counts = {"search_failed": searches["failed"], "search_reasons": searches["reasons"]} if self.scored else {}
        own = self.held.of_battle(status)
        self.held = self.held.after(status, stream.anomalies)
        found = len(own) if own is not None else stream.found
        self.battles[tag] = {**counts, "anomalies": found}
        if own:
            log.warning("cg_battle_anomalies", battle=tag, count=found, what=anomalies.short(own))
        if searches["failed"]:
            log.warning("cg_search_failures", battle=tag, failed=searches["failed"], reasons=searches["reasons"])
        path = self.log.path(tag)
        if path is not None:
            named = path.name == "cg-messages.jsonl"
            path = path.with_name("cg-summary.json") if named else path.with_suffix(".summary.json")
        self._write(path, {"battle": tag, "model": counts, "anomalies": {"count": found, "listed": own},
                           "status": status})  # fmt: skip

    def _write(self, path: Path | None, value: Any) -> None:
        if path is None:
            self.written.append(value)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=1, ensure_ascii=False, default=str), encoding="utf-8")

    def _sync(self) -> None:
        """A CG that (re)started has seen nothing: every battle's stream starts again from battle_start."""
        generation = self.transport.ensure()
        if generation != self.generation:
            self.generation = generation
            self.held = anomalies.Held()  # a new CG holds none
            self.streams = {tag: Stream(tag, brought=s.brought) for tag, s in self.streams.items()}

    def _answer(self, reply: dict, request: Request, notes: dict) -> Answer:
        error, given = reply.get("error"), reply.get("notes")
        cg: dict = given if isinstance(given, dict) else {}
        if error is not None and not isinstance(reply.get("order"), dict):
            raise CGError(f"CG error: {error}")
        try:
            order = slots.order_of(reply, request, automatic=not cg.get("last_resort"))
        except CGError as problem:
            if cg.get("last_resort"):
                raise CGError(f"CG's last resort ({cg.get('why')}) cannot be placed: {problem}") from problem
            raise
        if cg.get("last_resort") or cg.get("replaced"):
            log.warning("cg_order_flagged", battle=request.battle_tag, seq=request.request_id, notes=cg)
        out = {**notes, "cg": reply.get("notes")} if "notes" in reply else dict(notes)
        out["cg_anomalies"] = self._stream(request.battle_tag).found  # this battle's, as CG's count runs on
        if error is not None:
            out["cg_error"] = error  # a stale seq: CG's earlier order for it
        member = slots.active_member(request.team, request.offer)
        if member is not None and request.offer.moves_read:
            mismatches = slots.row_mismatches(request.team, member, request.offer)
            if mismatches:
                out["row_mismatch"] = mismatches
        return Answer(order, out)

    def _budget(self, deadline: float, limit: float | None = None) -> float:
        """The call's timeout: cg.timeout_s (or `limit`), never past the deadline less the tap reserve."""
        timeout = self.cfg.timeout_s if limit is None else limit
        if self.clock is not None:
            timeout = min(timeout, deadline - self.clock.now() - self.tap_reserve - MARGIN_S)
        if timeout <= 0:
            raise CGTimeout("no time left to ask CG")
        return timeout

    def _stream(self, tag: str) -> Stream:
        """The battle's stream; a new one starts from the anomalies CG holds from earlier battles."""
        if tag not in self.streams:
            self.streams[tag] = Stream(tag, anomalies=self.held.count)
        return self.streams[tag]

    def _recorder(self, tag: str):
        def record(direction: str, value) -> None:
            self.log.write(tag, direction, value, self.transport.generation)

        return record

    def _status_recorder(self, tag: str):
        """A status query is not part of the battle's stream (as in CG's own record): kept as notes."""

        def record(direction: str, value) -> None:
            self._note(tag, {"status_query" if direction == "sent" else f"status_{direction}": value})

        return record

    def _note(self, tag: str, value: dict) -> None:
        self.log.write(tag, "note", value, self.transport.generation)


def contract_problems(reply: Any) -> list[str]:
    """CG's status names the LIVE contract it speaks (`contract`); it must read the version pcsa sends. A status
    without one (a stand-in) is not checked."""
    status = reply.get("status") if isinstance(reply, dict) else None
    found = status.get("contract") if isinstance(status, dict) else None
    if found is None:
        return []
    have, want = version_key(found), version_key(VERSION)
    if have is None or want is None or have < want:
        return [f"CG speaks LIVE contract {found}, older than pcsa's {VERSION}"]
    return []


def search_failure(notes: dict) -> str | None:
    """What a reply's notes say when lookahead with a scorer did not search a turn or replace request with more than
    one legal action (the scorer failed and max damage answered); None when it searched or had nothing to search
    (`answered_by` "single" or "none", SCORER.md 0.3 section 9). CG's notes.search then is missing, or says
    `answered_by: fallback` with a `reason`, or has no `scorer` block. Only a Champions Gym build older than SCORER.md
    section 9 gives a searched request no notes.search at all, and pcsa's start-up refuses such a build (it reports no
    player_status for lookahead with a scorer, `startup.scorer_problems`)."""
    legal = notes.get("legal")
    if notes.get("kind") not in ("turn", "replace") or not isinstance(legal, list) or len(legal) <= 1:
        return None
    if any(notes.get(k) for k in ("repeated", "replayed", "last_resort")):  # answered without asking the player
        return None
    search = notes.get("search")
    if not isinstance(search, dict):
        return "no notes.search"
    if search.get("answered_by") in ("single", "none"):
        return None
    if search.get("answered_by") == "fallback":
        return f"answered_by fallback: {search.get('reason')}"
    if not isinstance(search.get("scorer"), dict):
        return "notes.search has no scorer block"
    return None


def _error_about(reply: dict, kind: str) -> bool:
    """CG could not read our request of this kind (its error replies name the message type)."""
    return "error" in reply and reply.get("type") == kind and "seq" not in reply


def _errors(replies: list) -> list[dict]:
    return [r for r in replies if isinstance(r, dict) and "error" in r]
