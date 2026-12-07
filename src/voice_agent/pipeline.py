"""Run a whole recorded call: audio -> caller turns -> agent replies (+ spoken replies) -> summary and call log.
Also runs the 12 demo calls and checks each against its expected result.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .agent import CallResult, Receptionist
from .calendar import build_demo_calendar
from .config import DEMO_DIR, Settings
from .llm import LLM
from .speech import SpeechError, Transcription, synthesize, transcribe_call, tts_backend

CALLS_FILE = DEMO_DIR / "calls" / "calls.yaml"


@dataclass
class CallRun:
    result: CallResult
    transcription: Transcription
    audio_replies: list[Path] = field(default_factory=list)
    tts: str = "none"

    def reply_to(self, turn: int) -> str:
        """The agent's reply to caller turn `turn` (1-based)."""
        agent = [t.text for t in self.result.transcript if t.speaker == "agent"]
        return agent[turn] if turn < len(agent) else ""


def run_call(receptionist: Receptionist, path: str | Path, caller_id: str | None = None,
             speak_dir: str | Path | None = None) -> CallRun:
    settings = receptionist.settings
    transcription = transcribe_call(path, settings.stt, settings.whisper_model)
    if not transcription.turns:
        raise SpeechError(f"{Path(path).name}: no speech found")
    session = receptionist.start_call(caller_id, Path(path).name)
    replies = [session.transcript[0].text]
    for turn in transcription.turns:
        replies.append(session.handle(turn))
    result = session.finish()
    run = CallRun(result, transcription)
    if speak_dir:
        backend = tts_backend(settings.tts, settings.piper_voice)
        run.tts = backend
        folder = Path(speak_dir)
        folder.mkdir(parents=True, exist_ok=True)
        for i, text in enumerate(replies):
            spoken = synthesize(text, folder / f"{Path(path).stem}_reply_{i:02d}.wav", backend,
                                settings.piper_voice)
            if spoken:
                run.audio_replies.append(spoken)
    return run


def load_demo_calls(path: str | Path = CALLS_FILE) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def check_call(run: CallRun, expect: dict, receptionist: Receptionist) -> list[str]:
    """Compare a finished call with its expected result. Returns the problems (empty = pass)."""
    r = run.result
    problems = []
    if r.outcome != expect["outcome"]:
        problems.append(f"outcome {r.outcome}, expected {expect['outcome']}")
    if r.language != expect.get("language", "en"):
        problems.append(f"language {r.language}, expected {expect.get('language', 'en')}")
    if "appointment" in expect:
        want = expect["appointment"]
        got = {"name": r.name, "date": (r.appointment or {}).get("day"), "time": (r.appointment or {}).get("time")}
        if got != want:
            problems.append(f"appointment {got}, expected {want}")
        booked = {(a.day, a.time) for a in receptionist.calendar.find(want["name"])}
        in_calendar = (want["date"], want["time"]) in booked
        if in_calendar != (expect["outcome"] in ("booked", "rescheduled")):
            problems.append(f"calendar state wrong for {want}")
    if "previous" in expect:
        got = r.previous or {}
        if {"date": got.get("day"), "time": got.get("time")} != expect["previous"]:
            problems.append(f"previous appointment {got}, expected {expect['previous']}")
    if "topics" in expect and r.topics != expect["topics"]:
        problems.append(f"topics {r.topics}, expected {expect['topics']}")
    if "callback" in expect:
        open_callbacks = [c for c in receptionist.calendar.callbacks() if c["call_id"] == r.call_id]
        got = {"name": r.name, "reason": (r.callback or {}).get("reason")}
        if got != expect["callback"] or not open_callbacks:
            problems.append(f"callback {got} (logged: {len(open_callbacks)}), expected {expect['callback']}")
    for turn, text in (expect.get("reply_contains") or {}).items():
        if text.lower() not in run.reply_to(int(turn)).lower():
            problems.append(f"reply {turn} doesn't contain '{text}': {run.reply_to(int(turn))!r}")
    return problems


@dataclass
class DemoOutcome:
    call: dict
    problems: list[str]
    run: CallRun | None

    @property
    def passed(self) -> bool:
        return not self.problems


def run_demo_calls(settings: Settings | None = None, llm: LLM | None = None,
                   calls: list[dict] | None = None) -> list[DemoOutcome]:
    """Every demo call on its own fresh demo calendar, so the results never depend on the order."""
    settings = settings or Settings()
    calls = calls if calls is not None else load_demo_calls()
    outcomes = []
    with tempfile.TemporaryDirectory() as tmp:
        for call in calls:
            db = Path(tmp) / f"{call['id']}.db"
            calendar = build_demo_calendar(db, settings.current_time())
            receptionist = Receptionist(llm, settings, calendar)
            try:
                run = run_call(receptionist, CALLS_FILE.parent / f"{call['id']}.wav", call.get("caller_id"))
            except SpeechError as err:
                outcomes.append(DemoOutcome(call, [str(err)], None))
                continue
            outcomes.append(DemoOutcome(call, check_call(run, call["expect"], receptionist), run))
    return outcomes
