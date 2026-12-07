"""Command line.

    voice-agent call demo_data/calls/booking_01.wav            # a recorded call (or its .txt transcript)
    voice-agent call demo_data/calls/booking_01.wav --speak output/replies
    voice-agent chat                                           # type as the caller
    voice-agent demo                                           # the 12 demo calls, each checked
    voice-agent calendar --day 2027-01-14
    voice-agent log                                            # recent calls and open callbacks
    voice-agent reset                                          # rebuild the demo calendar

Exit codes for `call`: 0 handled by the agent, 1 not resolved, 2 bad input (file, audio or speech-to-text problem),
3 handed over to a person. `demo` returns 0 when every call passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date
from pathlib import Path

from .agent import Receptionist
from .calendar import build_demo_calendar
from .config import Settings
from .pipeline import CallRun, run_call, run_demo_calls
from .speech import SpeechError

EXIT = {"booked": 0, "rescheduled": 0, "cancelled": 0, "answered": 0, "unresolved": 1, "handover": 3}


def render(run: CallRun) -> str:
    r = run.result
    out = [f"Speech-to-text: {run.transcription.method}"
           + (f" ({run.transcription.note})" if run.transcription.note else ""), ""]
    for turn in r.transcript:
        out.append(f"{'AGENT ' if turn.speaker == 'agent' else 'CALLER'}: {turn.text}")
    out += ["", f"Outcome:  {r.outcome}" + (f" ({r.language})" if r.language != "en" else ""),
            f"Summary:  {r.summary}", f"Saved as call #{r.call_id}"]
    if run.audio_replies:
        out.append(f"Spoken replies ({run.tts}): {len(run.audio_replies)} WAV files in {run.audio_replies[0].parent}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="voice-agent", description="Phone receptionist for Lindenhof Physio.")
    parser.add_argument("--provider", help="demo | gemini | ollama (default: LLM_PROVIDER or demo)")
    parser.add_argument("--db", help="calendar and call log (default: DB_PATH or demo_data/practice.db)")
    parser.add_argument("--stt", help="auto | whisper | transcript (default: STT_PROVIDER or auto)")
    sub = parser.add_subparsers(dest="command", required=True)
    call = sub.add_parser("call", help="handle a recorded call (.wav) or a transcript (.txt)")
    call.add_argument("file")
    call.add_argument("--caller-id", default=None)
    call.add_argument("--speak", metavar="DIR", help="also save the spoken replies as WAV files here")
    call.add_argument("--json", action="store_true")
    sub.add_parser("chat", help="type as the caller; an empty line or Ctrl+Z / Ctrl+D ends the call")
    sub.add_parser("demo", help="run and check the 12 demo calls")
    cal = sub.add_parser("calendar", help="show one day of the calendar")
    cal.add_argument("--day", help="YYYY-MM-DD (default: today)")
    sub.add_parser("log", help="recent calls and callbacks")
    sub.add_parser("reset", help="rebuild the demo calendar and clear the call log")
    args = parser.parse_args(argv)

    settings = Settings()
    if args.provider:
        settings.provider = args.provider
    if args.db:
        settings.db_path = args.db
    if args.stt:
        settings.stt = args.stt

    if args.command == "reset":
        build_demo_calendar(settings.db_path, settings.current_time())
        print(f"Demo calendar rebuilt: {settings.db_path}")
        return 0
    if args.command == "demo":
        try:
            outcomes = run_demo_calls(settings)
        except ValueError as err:
            print(err, file=sys.stderr)
            return 2
        for o in outcomes:
            result = o.run.result.outcome if o.run else "error"
            print(f"{'PASS' if o.passed else 'FAIL'}  {o.call['id']:24} {result:12} {'; '.join(o.problems)}")
        passed = sum(o.passed for o in outcomes)
        print(f"\n{passed}/{len(outcomes)} demo calls passed")
        return 0 if passed == len(outcomes) else 1

    try:
        receptionist = Receptionist(settings=settings)
    except (ValueError, ImportError) as err:
        print(err, file=sys.stderr)
        return 2

    if args.command == "calendar":
        try:
            day = date.fromisoformat(args.day) if args.day else settings.current_time().date()
        except ValueError:
            print("Use --day YYYY-MM-DD", file=sys.stderr)
            return 2
        print(f"{day:%A %d %B %Y}")
        rows = receptionist.calendar.day_view(day)
        if not rows:
            print("  closed")
        for row in rows:
            print(f"  {row['time']}  {'booked  ' + row['patient'] if row['status'] == 'booked' else 'free'}")
        return 0
    if args.command == "log":
        for c in receptionist.calendar.calls(20):
            print(f"#{c['id']:<3} {c['started_at']}  {c['outcome']:11} {c['source'] or '':26} {c['summary']}")
        callbacks = [c for c in receptionist.calendar.callbacks() if c["status"] == "open"]
        print(f"\nOpen callbacks: {len(callbacks)}")
        for c in callbacks:
            print(f"  {c['name'] or 'unknown'} ({c['caller_id'] or 'no caller ID'}): {c['reason']}")
        return 0
    if args.command == "chat":
        session = receptionist.start_call(source="cli chat")
        print(f"AGENT : {session.transcript[0].text}")
        for line in sys.stdin:
            if not line.strip():
                break
            print(f"AGENT : {session.handle(line)}")
        result = session.finish()
        print(f"\nOutcome: {result.outcome}. Summary: {result.summary}")
        return EXIT[result.outcome]

    path = Path(args.file)
    try:
        run = run_call(receptionist, path, args.caller_id, args.speak)
    except SpeechError as err:
        print(f"Can't process {path.name}: {err}", file=sys.stderr)
        return 2
    if args.json:
        data = asdict(run.result) | {"speech_to_text": run.transcription.method,
                                     "audio_replies": [str(p) for p in run.audio_replies]}
        print(json.dumps(data, indent=2, ensure_ascii=False))
    else:
        print(render(run))
    return EXIT[run.result.outcome]


if __name__ == "__main__":
    raise SystemExit(main())
