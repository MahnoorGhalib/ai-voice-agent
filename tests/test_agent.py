"""Intent detection, booking rules, reschedule / cancel, handover, the 12 demo calls and the CLI. All offline."""

from __future__ import annotations

import json
from datetime import date, datetime

import pytest

from tests.conftest import talk
from voice_agent.agent import Understanding
from voice_agent.calendar import BookingError, build_demo_calendar, slot_times
from voice_agent.cli import main
from voice_agent.demo import DemoLLM, understand
from voice_agent.faq import FAQ
from voice_agent.pipeline import load_demo_calls, run_demo_calls
from voice_agent.when import parse_day, parse_time

TODAY = date(2027, 1, 11)
NOW = datetime(2027, 1, 11, 9, 0)
CALLS = load_demo_calls()


# ---------- intent detection, every intent ----------
@pytest.mark.parametrize("text, intent", [
    ("I'd like to book an appointment", "book"),
    ("Can I come in on Thursday?", "book"),
    ("Ich möchte einen Termin", "book"),
    ("I need to move my appointment", "reschedule"),
    ("Can I reschedule my appointment?", "reschedule"),
    ("Ich muss meinen Termin verschieben", "reschedule"),
    ("I have to cancel my appointment", "cancel"),
    ("Ich möchte absagen", "cancel"),
    ("When are you open on Saturday?", "hours"),
    ("What are your opening hours?", "hours"),
    ("How much does a session cost?", "prices"),
    ("Was kostet eine Behandlung?", "prices"),
    ("Where exactly are you?", "address"),
    ("What's your address?", "address"),
    ("Do you take private insurance?", "faq"),
    ("Is there parking?", "faq"),
    ("Can I speak to a real person?", "human"),
    ("I want to talk to someone", "human"),
    ("Hello", "greeting"),
    ("Thanks, bye", "goodbye"),
    ("Danke, tschüss", "goodbye"),
    ("Yes please", "affirm"),
    ("Ja", "affirm"),
    ("No", "deny"),
    ("Tuesday at 10", "inform"),
    ("My name is Jonas Fairbank", "inform"),
    ("Um, the thing from last time", "unclear"),
])
def test_intent_detection(text, intent):
    assert understand(text, None)["intent"] == intent


def test_names_language_and_anger():
    assert understand("Hi, it's Clara Redfern. I need to move my appointment.", None)["name"] == "Clara Redfern"
    assert understand("Max Ashdown here.", None)["name"] == "Max Ashdown"
    assert understand("Ida Merriweather.", "the caller's name")["name"] == "Ida Merriweather"
    assert understand("Ida Merriweather.", None)["name"] is None  # a bare name only counts when asked for
    assert understand("I'm sorry, what?", None)["name"] is None
    assert understand("Sprechen Sie Deutsch? Ich heiße Lea Kestrel.", None)["language"] == "de"
    assert understand("Hello, I'd like to book", None)["language"] == "en"
    assert understand("This is ridiculous, I've been waiting for days!", None)["angry"] is True
    assert understand("Can I book on Friday?", None)["angry"] is False


def test_model_reply_is_validated():
    u = Understanding.from_reply({"intent": "launch_rocket", "name": "  Ann Example. ", "language": "German"})
    assert u.intent == "unclear" and u.name == "Ann Example" and u.language == "de"
    assert Understanding.from_reply("not json").intent == "unclear"


# ---------- day and time parsing ----------
@pytest.mark.parametrize("text, day, at", [
    ("Tuesday at 10 in the morning", date(2027, 1, 12), "10:00"),
    ("Thursday at 2 pm", date(2027, 1, 14), "14:00"),
    ("Monday the 18th at 8 am", date(2027, 1, 18), "08:00"),
    ("Am Freitag um neun Uhr", date(2027, 1, 15), "09:00"),
    ("morgen um halb zehn", date(2027, 1, 12), "09:30"),
    ("today at half past ten", TODAY, "10:30"),
    ("next week Tuesday", date(2027, 1, 19), None),
    ("20 January", date(2027, 1, 20), None),
    ("18.01.", date(2027, 1, 18), None),
])
def test_day_and_time(text, day, at):
    assert parse_day(text, TODAY) == day and parse_time(text) == at


def test_time_rules():
    assert parse_time("3:30 then") == "15:30"          # 1-7 without am/pm = afternoon
    assert parse_time("9 is fine", bare_number=True) == "09:00"
    assert parse_time("waiting for three days") is None
    assert parse_time("nine", bare_number=False) is None


# ---------- booking rules ----------
def test_no_double_booking(calendar):
    calendar.book("Ann Example", date(2027, 1, 12), "10:00")
    with pytest.raises(BookingError) as err:
        calendar.book("Bob Example", date(2027, 1, 12), "10:00")
    assert err.value.code == "taken"


def test_database_blocks_double_booking_even_without_the_check(calendar):
    import sqlite3

    calendar.book("Ann Example", date(2027, 1, 12), "10:00")
    with sqlite3.connect(calendar.db_path) as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("INSERT INTO appointments (day, time, patient) VALUES ('2027-01-12', '10:00', 'Sneaky')")


def test_cancelled_slot_can_be_booked_again(calendar):
    first = calendar.book("Ann Example", date(2027, 1, 12), "10:00")
    calendar.cancel(first.id)
    assert calendar.book("Bob Example", date(2027, 1, 12), "10:00").patient == "Bob Example"


@pytest.mark.parametrize("day, at, code", [
    (date(2027, 1, 10), "10:00", "past"),          # yesterday
    (date(2027, 1, 11), "08:30", "past"),          # earlier today
    (date(2027, 1, 16), "10:00", "closed"),        # Saturday
    (date(2027, 1, 15), "15:00", "outside_hours"),  # Friday closes at 14:00
    (date(2027, 1, 12), "07:30", "outside_hours"),
    (date(2027, 1, 12), "17:30", None),            # last slot of the day is fine
    (date(2027, 1, 12), "18:00", "outside_hours"),
    (date(2027, 1, 12), "10:15", "off_grid"),
    (date(2027, 2, 15), "10:00", "outside_window"),
])
def test_booking_rules(calendar, day, at, code):
    if code is None:
        calendar.check_slot(day, at)
        return
    with pytest.raises(BookingError) as err:
        calendar.check_slot(day, at)
    assert err.value.code == code


def test_opening_hours_and_demo_calendar(calendar):
    assert slot_times(date(2027, 1, 12))[0] == "08:00" and len(slot_times(date(2027, 1, 12))) == 20
    assert len(slot_times(date(2027, 1, 15))) == 12 and slot_times(date(2027, 1, 16)) == []
    assert calendar.free_slots(date(2027, 1, 13)) == []                       # Wednesday fully booked
    assert calendar.free_slots(TODAY)[0] > "09:00"                            # nothing earlier today
    alternatives = calendar.alternatives(date(2027, 1, 13), None)
    assert alternatives and all(d > date(2027, 1, 13) for d, _ in alternatives)


def test_demo_calendar_is_reproducible(tmp_path):
    a = build_demo_calendar(tmp_path / "a.db", NOW)
    b = build_demo_calendar(tmp_path / "b.db", NOW)
    days = [date(2027, 1, d) for d in range(11, 23)]
    assert [a.day_view(d) for d in days] == [b.day_view(d) for d in days]


def test_agent_refuses_past_and_closed_days(receptionist):
    replies, result = talk(receptionist, "I'm Ann Example, can I book yesterday at 10?", "Saturday at 10 then",
                           "Friday at 13:00")
    assert "in the past" in replies[0] and "closed on Saturdays" in replies[1]
    assert result.outcome == "booked" and result.appointment == {"day": "2027-01-15", "time": "13:00"}


def test_agent_offers_free_times_when_only_a_day_is_given(receptionist):
    replies, _ = talk(receptionist, "Book me in on Tuesday please, I'm Ann Example")
    assert replies[0].startswith("On Tuesday 12 January I have 08:00, 10:00, 10:30 or 11:00 free")


def test_agent_never_double_books(receptionist):
    _, first = talk(receptionist, "I'm Ann Example, book me Tuesday at 10am")
    replies, second = talk(receptionist, "I'm Bob Example, book me Tuesday at 10am", "Thanks, bye")
    assert first.outcome == "booked" and "already taken" in replies[0] and second.outcome == "unresolved"


# ---------- reschedule and cancel ----------
def test_reschedule(receptionist):
    replies, result = talk(receptionist, "Hi, it's Clara Redfern. I need to move my appointment.",
                           "Thursday at 2 pm", "Friday at 11")
    assert "Tuesday 12 January at 09:00" in replies[0] and "already taken" in replies[1]
    assert result.outcome == "rescheduled" and result.previous == {"day": "2027-01-12", "time": "09:00"}
    assert receptionist.calendar.is_free(date(2027, 1, 12), "09:00")


def test_reschedule_without_an_appointment_offers_a_booking(receptionist):
    replies, result = talk(receptionist, "I'm Nobody Known and I'd like to move my appointment", "Friday at 11")
    assert "couldn't find" in replies[0] and result.outcome == "booked"


def test_cancel_needs_a_yes(receptionist):
    replies, result = talk(receptionist, "I have to cancel my appointment. My name is Paul Thornbury.", "No")
    assert "Shall I cancel it?" in replies[0] and "keep the appointment" in replies[1]
    assert result.outcome == "unresolved" and not receptionist.calendar.is_free(date(2027, 1, 14), "08:30")
    _, result = talk(receptionist, "Please cancel my appointment, I'm Paul Thornbury", "Yes")
    assert result.outcome == "cancelled" and receptionist.calendar.is_free(date(2027, 1, 14), "08:30")


def test_cancel_in_german(receptionist):
    replies, result = talk(receptionist, "Ich möchte meinen Termin absagen. Ich heiße Paul Thornbury.", "Ja")
    assert "Soll ich ihn absagen?" in replies[0] and "abgesagt" in replies[1] and result.language == "de"


# ---------- handover ----------
def test_handover_when_asked(receptionist):
    replies, result = talk(receptionist, "Can I speak to a real person? This is Ann Example.")
    assert "call you back" in replies[0] and result.outcome == "handover"
    callback = receptionist.calendar.callbacks()[0]
    assert callback["name"] == "Ann Example" and callback["call_id"] == result.call_id


def test_handover_when_angry(receptionist):
    replies, result = talk(receptionist, "This is unacceptable, nobody called me back!", "Ann Example")
    assert replies[0].startswith("I'm really sorry") and result.callback == {"name": "Ann Example",
                                                                              "reason": "complaint"}


def test_handover_when_unsure(receptionist):
    replies, result = talk(receptionist, "Hmm, the thing", "You know, the other thing", "Ann Example")
    assert "I didn't quite get that" in replies[0] and "not able to help" in replies[1]
    assert result.outcome == "handover" and result.callback["reason"] == "could not understand the request"


# ---------- FAQ (retrieval) ----------
def test_faq_answers_only_from_the_practice_information(receptionist):
    faq = FAQ(receptionist.settings.faq_path)
    assert faq.search("How much is a session?")[0][0].id == "prices"
    assert faq.search("Wo kann ich parken?")[0][0].id == "parking"
    assert faq.search("quantum physics") == []
    replies, result = talk(receptionist, "Do you have parking?", "Was kostet eine Behandlung?")
    assert "parking spaces" in replies[0] and "45 Euro" in replies[1] and result.topics == ["parking", "prices"]


def test_question_during_a_booking_continues_the_booking(receptionist):
    replies, result = talk(receptionist, "I'd like to book, I'm Ann Example", "How much does it cost?",
                           "Tuesday at 10")
    assert "45 euros" in replies[1] and "Which day and time" in replies[1] and result.outcome == "booked"


# ---------- the 12 demo calls, end to end ----------
def test_there_are_12_demo_calls_with_audio_and_transcripts():
    from voice_agent.pipeline import CALLS_FILE

    assert len(CALLS) == 12
    for call in CALLS:
        text = (CALLS_FILE.parent / f"{call['id']}.txt").read_text(encoding="utf-8").splitlines()
        assert text == call["turns"] and (CALLS_FILE.parent / f"{call['id']}.wav").exists()


@pytest.fixture(scope="module")
def demo_outcomes():
    from voice_agent.config import Settings

    settings = Settings(provider="demo", stt="transcript", tts="none", now="2027-01-11 09:00")
    return {o.call["id"]: o for o in run_demo_calls(settings, DemoLLM())}


@pytest.mark.parametrize("call", CALLS, ids=[c["id"] for c in CALLS])
def test_demo_call(demo_outcomes, call):
    outcome = demo_outcomes[call["id"]]
    assert outcome.passed, outcome.problems
    assert outcome.run.result.summary and outcome.run.transcription.segments == len(call["turns"])


def test_check_call_reports_problems(demo_outcomes, receptionist):
    from voice_agent.pipeline import check_call

    run = demo_outcomes["booking_01"].run
    problems = check_call(run, {"outcome": "cancelled", "topics": ["prices"]}, receptionist)
    assert any("outcome booked" in p for p in problems) and any("topics" in p for p in problems)


# ---------- CLI exit codes ----------
def run_cli(settings, *args):
    return main(["--provider", "demo", "--db", settings.db_path, "--stt", "transcript", *args])


def test_cli_handled_exit_0(settings, capsys):
    assert run_cli(settings, "call", "demo_data/calls/booking_01.wav") == 0
    out = capsys.readouterr().out
    assert "Outcome:  booked" in out and "CALLER: My name is Jonas Fairbank." in out


def test_cli_unresolved_exit_1(settings, tmp_path):
    transcript = tmp_path / "call.txt"
    transcript.write_text("I'd like to book an appointment\nActually, never mind, bye\n", encoding="utf-8")
    assert run_cli(settings, "call", str(transcript)) == 1


def test_cli_bad_input_exit_2(settings, tmp_path, capsys):
    assert run_cli(settings, "call", "missing.wav") == 2
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"not audio")
    assert run_cli(settings, "call", str(bad)) == 2
    assert run_cli(settings, "call", "demo_data/faq.yaml") == 2
    assert main(["--provider", "nope", "--db", settings.db_path, "call", "x.wav"]) == 2
    with pytest.raises(SystemExit) as stop:
        main([])
    assert stop.value.code == 2


def test_cli_handover_exit_3(settings):
    assert run_cli(settings, "call", "demo_data/calls/human_01.wav") == 3
    assert run_cli(settings, "call", "demo_data/calls/angry_01.wav") == 3


def test_cli_json_demo_calendar_log_reset(settings, capsys):
    assert run_cli(settings, "call", "demo_data/calls/reschedule_01.wav", "--json") == 0
    data = json.loads(capsys.readouterr().out)
    assert data["outcome"] == "rescheduled" and data["speech_to_text"] == "transcript"
    assert run_cli(settings, "demo") == 0
    assert "12/12 demo calls passed" in capsys.readouterr().out
    assert run_cli(settings, "calendar", "--day", "2027-01-15") == 0
    assert "11:00  booked  Clara Redfern" in capsys.readouterr().out
    assert run_cli(settings, "log") == 0
    assert "Clara Redfern moved their appointment" in capsys.readouterr().out
    assert run_cli(settings, "reset") == 0
    assert run_cli(settings, "calendar", "--day", "2027-01-16") == 0
    assert "closed" in capsys.readouterr().out
    assert run_cli(settings, "calendar", "--day", "Friday") == 2


def test_cli_chat(settings, monkeypatch, capsys):
    import io

    monkeypatch.setattr("sys.stdin", io.StringIO("I'm Ann Example, book Tuesday at 10am\nbye\n\n"))
    assert run_cli(settings, "chat") == 0
    assert "Outcome: booked" in capsys.readouterr().out
