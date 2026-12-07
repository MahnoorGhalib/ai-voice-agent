"""The receptionist: one CallSession per call. The LLM understands each caller turn; code decides what happens.

    caller text -> understand (LLM: intent, name, day, time, language, angry)
                -> resolve day and time in code (when.py)
                -> policy (code): answer from the FAQ, fill the booking details, book / move / cancel in the
                   calendar (which enforces the rules), or hand over to a person
                -> reply text from templates (English or German) -> text-to-speech (outside this module)

Actions on the calendar never come from the model's words directly: the model only fills in details, so it can't
invent an appointment, skip a rule or double-book.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import date

from .calendar import Appointment, BookingError, Calendar, build_demo_calendar
from .config import Settings
from .faq import FAQ
from .llm import LLM, build_llm, parse_json
from .prompts import (
    FAQ_SYSTEM,
    INTENTS,
    SUMMARY_SYSTEM,
    UNDERSTAND_SYSTEM,
    faq_user,
    summary_user,
    understand_user,
)
from .when import parse_day, parse_time

FAQ_INTENTS = {"hours": "hours", "prices": "prices", "address": "address", "faq": None}
WEEKDAYS_DE = ["Montag", "Dienstag", "Mittwoch", "Donnerstag", "Freitag", "Samstag", "Sonntag"]
MONTHS_DE = ["Januar", "Februar", "März", "April", "Mai", "Juni", "Juli", "August", "September", "Oktober",
             "November", "Dezember"]
EXPECTING = {"name": "the caller's name", "datetime": "a day and time", "confirm_cancel": "yes or no",
             "callback_name": "the caller's name"}

T = {
    "greeting": {"en": "Lindenhof Physio, good morning! How can I help you?",
                 "de": "Lindenhof Physio, guten Tag! Wie kann ich Ihnen helfen?"},
    "switch_de": {"en": "", "de": "Ja, natürlich, gerne auch auf Deutsch. "},
    "ask_name": {"en": "May I have your name, please?", "de": "Darf ich bitte Ihren Namen haben?"},
    "ask_datetime": {"en": "Thank you, {name}. Which day and time would suit you?",
                     "de": "Danke, {name}. An welchem Tag und um wie viel Uhr möchten Sie kommen?"},
    "ask_time_on": {"en": "On {day} I have {slots} free. Which time suits you?",
                    "de": "Am {day} ist {slots} frei. Welche Uhrzeit passt Ihnen?"},
    "booked": {"en": "You're booked for {when}, {name}. Is there anything else I can do for you?",
               "de": "Ich habe Sie für {when} eingetragen, {name}. Kann ich sonst noch etwas für Sie tun?"},
    "taken": {"en": "Sorry, {when} is already taken. {offer}",
              "de": "{when} ist leider schon vergeben. {offer}"},
    "full_day": {"en": "Sorry, {day} is fully booked. {offer}",
                 "de": "Der {day} ist leider ausgebucht. {offer}"},
    "rule": {"en": "Sorry, {reason}. {offer}", "de": "Das geht leider nicht: {reason}. {offer}"},
    "offer": {"en": "The nearest free times are {slots}. Which suits you?",
              "de": "Die nächsten freien Termine sind {slots}. Was passt Ihnen?"},
    "no_offer": {"en": "I'm afraid there are no free times in the next two weeks. A colleague can call you back.",
                 "de": "In den nächsten zwei Wochen ist leider nichts frei. Eine Kollegin kann Sie zurückrufen."},
    "found": {"en": "I can see your appointment on {when}.", "de": "Ich sehe Ihren Termin am {when}."},
    "ask_new_time": {"en": "When would you like to come instead?", "de": "Wann möchten Sie stattdessen kommen?"},
    "confirm_cancel": {"en": "Shall I cancel it?", "de": "Soll ich ihn absagen?"},
    "cancelled": {"en": "Done. Your appointment on {when} is cancelled. Anything else?",
                  "de": "Erledigt. Ihr Termin am {when} ist abgesagt. Kann ich sonst noch helfen?"},
    "kept": {"en": "All right, I'll keep the appointment. Anything else?",
             "de": "In Ordnung, der Termin bleibt bestehen. Kann ich sonst noch helfen?"},
    "moved": {"en": "Done. I've moved your appointment to {when}, {name}. Anything else?",
              "de": "Erledigt. Ich habe Ihren Termin auf {when} verschoben, {name}. Kann ich sonst noch helfen?"},
    "not_found": {"en": "I couldn't find an upcoming appointment for {name}. Would you like to book a new one?",
                  "de": "Ich finde keinen kommenden Termin für {name}. Möchten Sie einen neuen Termin buchen?"},
    "handover_angry": {"en": "I'm really sorry about that. ", "de": "Das tut mir wirklich leid. "},
    "handover": {"en": "I'll ask a colleague to call you back. May I have your name, please?",
                 "de": "Ich bitte eine Kollegin, Sie zurückzurufen. Darf ich Ihren Namen haben?"},
    "handover_done": {"en": "Thank you, {name}. A colleague will call you back today on this number.",
                      "de": "Danke, {name}. Eine Kollegin ruft Sie heute unter dieser Nummer zurück."},
    "unclear": {"en": "Sorry, I didn't quite get that. I can help with opening hours, prices, our address, and "
                      "booking, moving or cancelling appointments. What would you like to do?",
                "de": "Entschuldigung, das habe ich nicht ganz verstanden. Ich helfe bei Öffnungszeiten, Preisen, "
                      "unserer Adresse und bei Terminen. Was möchten Sie tun?"},
    "unsure_handover": {"en": "I'm sorry, I'm not able to help with that myself. ",
                        "de": "Dabei kann ich Ihnen leider nicht selbst helfen. "},
    "how_help": {"en": "How can I help you?", "de": "Wie kann ich Ihnen helfen?"},
    "goodbye": {"en": "Thank you for calling Lindenhof Physio. Goodbye!",
                "de": "Danke für Ihren Anruf bei Lindenhof Physio. Auf Wiederhören!"},
    "goodbye_open": {"en": "No problem, nothing has been booked. Call us any time. Goodbye!",
                     "de": "Kein Problem, es wurde nichts gebucht. Rufen Sie gern wieder an. Auf Wiederhören!"},
    "no_answer": {"en": "I don't have that information, but a colleague can call you back.",
                  "de": "Diese Information habe ich leider nicht, aber eine Kollegin kann Sie zurückrufen."},
}


def call_name(name: str | None, language: str) -> str:
    """How the agent addresses the caller: first name in English, full name in (formal) German."""
    if not name:
        return ""
    return name if language == "de" else name.split()[0]


def say(key: str, language: str, **values) -> str:
    return T[key][language].format(**values)


def fmt_when(day: date | str, at: str, language: str) -> str:
    day = date.fromisoformat(day) if isinstance(day, str) else day
    if language == "de":
        return f"{WEEKDAYS_DE[day.weekday()]}, {day.day}. {MONTHS_DE[day.month - 1]} um {at} Uhr"
    return f"{day:%A} {day.day} {day:%B} at {at}"


def fmt_day(day: date, language: str) -> str:
    if language == "de":
        return f"{WEEKDAYS_DE[day.weekday()]}, {day.day}. {MONTHS_DE[day.month - 1]}"
    return f"{day:%A} {day.day} {day:%B}"


def join_or(items: list[str], language: str) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + (" oder " if language == "de" else " or ") + items[-1]


@dataclass
class Understanding:
    intent: str = "unclear"
    name: str | None = None
    day: str | None = None
    time: str | None = None
    language: str = "en"
    angry: bool = False

    @classmethod
    def from_reply(cls, reply: object) -> Understanding:
        data = reply if isinstance(reply, dict) else {}
        intent = str(data.get("intent") or "unclear").lower()
        name = data.get("name")
        return cls(
            intent=intent if intent in INTENTS else "unclear",
            name=str(name).strip(" .,!?") if name else None,
            day=str(data["day"]) if data.get("day") else None,
            time=str(data["time"]) if data.get("time") else None,
            language="de" if str(data.get("language", "en")).lower()[:2] in ("de", "ge") else "en",
            angry=bool(data.get("angry")),
        )


@dataclass
class TurnRecord:
    speaker: str                 # caller | agent
    text: str
    intent: str | None = None
    action: str | None = None


@dataclass
class CallState:
    language: str = "en"
    task: str | None = None      # book | reschedule | cancel | handover
    name: str | None = None
    day: date | None = None
    time: str | None = None
    pending: str | None = None   # what the agent just asked for
    appointment: Appointment | None = None
    previous: dict | None = None
    unclear: int = 0
    outcome: str | None = None
    topics: list[str] = field(default_factory=list)
    callback_id: int | None = None
    callback_reason: str | None = None


@dataclass
class CallResult:
    call_id: int
    outcome: str
    language: str
    summary: str
    name: str | None
    appointment: dict | None
    previous: dict | None
    topics: list[str]
    callback: dict | None
    transcript: list[TurnRecord]


class Receptionist:
    """Shared parts (model, calendar, FAQ). Start one CallSession per call."""

    def __init__(self, llm: LLM | None = None, settings: Settings | None = None, calendar: Calendar | None = None):
        from pathlib import Path

        self.settings = settings or Settings()
        now = self.settings.current_time()
        if calendar is None:
            if not Path(self.settings.db_path).exists():
                calendar = build_demo_calendar(self.settings.db_path, now)
            else:
                calendar = Calendar(self.settings.db_path, now)
        self.calendar = calendar
        self.faq = FAQ(self.settings.faq_path)
        self.llm = llm or build_llm(self.settings)

    def start_call(self, caller_id: str | None = None, source: str = "chat") -> CallSession:
        return CallSession(self, caller_id, source)


class CallSession:
    def __init__(self, receptionist: Receptionist, caller_id: str | None, source: str):
        self.r = receptionist
        self.calendar = receptionist.calendar
        self.caller_id = caller_id
        self.source = source
        self.state = CallState()
        self.transcript: list[TurnRecord] = []
        self.finished: CallResult | None = None
        self.greet()

    # ---------- public ----------
    def greet(self) -> str:
        text = say("greeting", "en")
        self.transcript.append(TurnRecord("agent", text, action="greeting"))
        return text

    def handle(self, text: str) -> str:
        """Process one caller turn and return the agent's reply."""
        text = text.strip()
        self.transcript.append(TurnRecord("caller", text))
        if not text:
            reply, action = say("unclear", self.state.language), "unclear"
        else:
            u = self._understand(text)
            self.transcript[-1].intent = u.intent
            prefix = ""
            if u.language == "de" and self.state.language == "en":
                self.state.language = "de"
                prefix = say("switch_de", "de")
            elif u.language == "en" and self.state.language == "de" and u.intent not in (
                    "inform", "affirm", "deny", "goodbye", "unclear"):
                self.state.language = "en"
            reply, action = self._decide(u, text)
            reply = prefix + reply
        self.transcript.append(TurnRecord("agent", reply, action=action))
        return reply

    def finish(self) -> CallResult:
        """End the call: summarise it and save it to the call log (once)."""
        if self.finished:
            return self.finished
        s = self.state
        outcome = s.outcome or ("handover" if s.callback_id else "answered" if s.topics else "unresolved")
        appointment = {"day": s.appointment.day, "time": s.appointment.time} if s.appointment and s.outcome in (
            "booked", "rescheduled", "cancelled") else None
        facts = {"name": s.name, "outcome": outcome, "appointment": appointment, "previous": s.previous,
                 "topics": s.topics, "callback_reason": s.callback_reason, "language": s.language,
                 "turns": [f"{t.speaker}: {t.text}" for t in self.transcript]}
        summary = self.r.llm.complete(SUMMARY_SYSTEM, summary_user(facts)).strip() or outcome
        call_id = self.calendar.log_call(self.caller_id, self.source, s.language, outcome, summary,
                                         [asdict(t) for t in self.transcript])
        callback = None
        if s.callback_id:
            self.calendar.attach_callback(s.callback_id, call_id)
            callback = {"name": s.name, "reason": s.callback_reason}
        self.finished = CallResult(call_id, outcome, s.language, summary, s.name, appointment, s.previous,
                                   list(s.topics), callback, list(self.transcript))
        return self.finished

    # ---------- understanding ----------
    def _understand(self, text: str) -> Understanding:
        expecting = EXPECTING.get(self.state.pending or "")
        reply = self.r.llm.complete(UNDERSTAND_SYSTEM, understand_user(text, expecting, self.state.language))
        u = Understanding.from_reply(parse_json(reply, {}))
        if u.name and len(u.name.split()) > 4:
            u.name = None
        return u

    # ---------- policy ----------
    def _decide(self, u: Understanding, text: str) -> tuple[str, str]:
        s = self.state
        lang = s.language
        if u.name:
            s.name = u.name.title() if u.name.islower() else u.name
        booking_turn = u.intent in ("book", "reschedule", "inform") or s.task in ("book", "reschedule")
        if booking_turn:
            day = parse_day(u.day, self.calendar.now.date())
            at = parse_time(u.time, bare_number=s.pending == "datetime")
            if day:
                if day != s.day and not at:
                    s.time = None  # a new day without a time: offer the free times of that day
                s.day = day
            if at:
                s.time = at

        if u.angry:
            return self._start_handover("complaint", angry=True), "handover"
        if u.intent == "human":
            return self._start_handover("asked for a person"), "handover"
        if s.task == "handover":
            if s.name:
                return self._finish_handover(), "callback_logged"
            return say("ask_name", lang), "ask_name"

        if u.intent in ("book", "reschedule", "cancel") and s.task != u.intent:
            s.task, s.pending, s.unclear = u.intent, None, 0
            if u.intent != "reschedule":
                s.appointment = None
        if u.intent in FAQ_INTENTS:
            s.unclear = 0
            answer = self._answer_faq(text, FAQ_INTENTS[u.intent])
            if s.task and s.pending:
                answer += " " + self._progress()[0]
            return answer, "faq"
        if u.intent == "goodbye":
            open_task = s.task in ("book", "reschedule") and s.outcome is None
            s.pending = None
            return say("goodbye_open" if open_task else "goodbye", lang), "goodbye"
        if s.task:
            return self._progress(u)
        if u.intent == "greeting":
            return say("how_help", lang), "greeting"
        s.unclear += 1
        if s.unclear >= self.r.settings.max_unclear:
            return say("unsure_handover", lang) + self._start_handover("could not understand the request"), \
                "handover"
        return say("unclear", lang), "unclear"

    def _progress(self, u: Understanding | None = None) -> tuple[str, str]:
        s = self.state
        lang = s.language
        if s.task == "cancel" and s.pending == "confirm_cancel" and u is not None:
            if u.intent == "affirm":
                cancelled = self.calendar.cancel(s.appointment.id)
                s.outcome, s.task, s.pending = "cancelled", None, None
                s.appointment = cancelled
                return say("cancelled", lang, when=fmt_when(cancelled.day, cancelled.time, lang)), "cancelled"
            if u.intent == "deny":
                s.task, s.pending = None, None
                return say("kept", lang), "kept"
            return say("confirm_cancel", lang), "ask_confirm"

        if not s.name:
            s.pending = "name"
            return say("ask_name", lang), "ask_name"

        if s.task in ("reschedule", "cancel") and s.appointment is None:
            found = self.calendar.find(s.name)
            if not found:
                s.task, s.pending = "book", "datetime"
                return say("not_found", lang, name=s.name), "not_found"
            s.appointment = found[0]
            seen = say("found", lang, when=fmt_when(s.appointment.day, s.appointment.time, lang))
            if s.task == "cancel":
                s.pending = "confirm_cancel"
                return f"{seen} {say('confirm_cancel', lang)}", "ask_confirm"
            if not (s.day and s.time):
                s.pending = "datetime"
                return f"{seen} {say('ask_new_time', lang)}", "ask_datetime"

        if not s.day:
            s.pending = "datetime"
            return say("ask_datetime", lang, name=call_name(s.name, lang)), "ask_datetime"
        if not s.time:
            s.pending = "datetime"
            free = self.calendar.free_slots(s.day)
            try:
                self.calendar.check_day(s.day)
            except BookingError as err:
                return self._explain(err, s.day, None), "rule"
            if not free:
                return say("full_day", lang, day=fmt_day(s.day, lang), offer=self._offer(s.day, None)), "full_day"
            return say("ask_time_on", lang, day=fmt_day(s.day, lang), slots=join_or(free[:4], lang)), "ask_time"

        try:
            if s.task == "reschedule":
                old = s.appointment
                s.appointment = self.calendar.reschedule(old.id, s.day, s.time)
                s.previous = {"day": old.day, "time": old.time}
                s.outcome, s.task, s.pending = "rescheduled", None, None
                moved = say("moved", lang, when=fmt_when(s.day, s.time, lang), name=call_name(s.name, lang))
                return moved, "rescheduled"
            s.appointment = self.calendar.book(s.name, s.day, s.time)
            s.outcome, s.task, s.pending = "booked", None, None
            return say("booked", lang, when=fmt_when(s.day, s.time, lang), name=call_name(s.name, lang)), "booked"
        except BookingError as err:
            s.pending = "datetime"
            day, at = s.day, s.time
            s.time = None
            if err.code == "taken":
                return say("taken", lang, when=fmt_when(day, at, lang), offer=self._offer(day, at)), "taken"
            return self._explain(err, day, at), "rule"

    def _explain(self, err: BookingError, day: date, at: str | None) -> str:
        s = self.state
        if err.code in ("past", "outside_window"):
            s.day = None
            return say("rule", s.language, reason=str(err), offer=self._offer(None, at))
        if err.code == "closed":
            s.day = None
        return say("rule", s.language, reason=str(err), offer=self._offer(day, at))

    def _offer(self, day: date | None, at: str | None) -> str:
        lang = self.state.language
        slots = self.calendar.alternatives(day, at)
        if not slots:
            return say("no_offer", lang)
        groups: list[tuple[date, list[str]]] = []
        for d, t in slots:  # "Thursday 14 January at 08:00, 09:00 or 10:30"
            if groups and groups[-1][0] == d:
                groups[-1][1].append(t)
            else:
                groups.append((d, [t]))
        word = " um " if lang == "de" else " at "
        parts = [fmt_day(d, lang) + word + join_or(times, lang) + (" Uhr" if lang == "de" else "")
                 for d, times in groups]
        return say("offer", lang, slots="; ".join(parts))

    def _answer_faq(self, question: str, hint: str | None) -> str:
        lang = self.state.language
        hits = self.r.faq.search(question, k=2, hint=hint)
        if not hits:
            return say("no_answer", lang)
        self.state.topics.append(hits[0][0].id)
        facts = "\n".join(f"- {entry.text(lang)}" for entry, _ in hits)
        system = FAQ_SYSTEM.format(language="German" if lang == "de" else "English", facts=facts)
        answer = self.r.llm.complete(system, faq_user(question)).strip()
        return re.sub(r"\s+", " ", answer) or say("no_answer", lang)

    def _start_handover(self, reason: str, angry: bool = False) -> str:
        s = self.state
        s.task, s.callback_reason = "handover", reason
        prefix = say("handover_angry", s.language) if angry else ""
        if s.name:
            return prefix + self._finish_handover()
        s.pending = "callback_name"
        return prefix + say("handover", s.language)

    def _finish_handover(self) -> str:
        s = self.state
        if s.callback_id is None:
            s.callback_id = self.calendar.log_callback(None, s.name, self.caller_id, s.callback_reason or "")
        s.outcome, s.task, s.pending = "handover", None, None
        return say("handover_done", s.language, name=call_name(s.name, s.language))
