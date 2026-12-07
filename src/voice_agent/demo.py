"""Offline demo LLM: rules instead of a model, so the receptionist runs with NO API key (tests, CI, the demo).

It answers the same three prompts a real model gets, in the same format:
- understand: keyword rules for the intent, the language and anger; regexes for names, days and times
- FAQ: returns the best retrieved fact, in the caller's language
- summary: one sentence built from the call facts
"""

from __future__ import annotations

import json
import re
from datetime import date

from .when import parse_day, parse_time

GERMAN = re.compile(r"\b(ich|bitte|sprechen|deutsch|heiße|heisse|termin|danke|tschüss|tschuess|guten|möchte|"
                    r"moechte|uhr|kostet|wann|haben sie|nein|ja|montag|dienstag|mittwoch|donnerstag|freitag|"
                    r"absagen|verschieben|auf wiederhören)\b", re.IGNORECASE)
ANGRY = re.compile(r"ridiculous|unacceptable|terrible|furious|angry|annoyed|complain|outrageous|waiting for .* days|"
                   r"frechheit|unverschämt|unverschaemt|beschwer", re.IGNORECASE)
NAME_WORD = r"[A-ZÄÖÜ][a-zäöüß]+(?:-[A-ZÄÖÜ][a-zäöüß]+)?"
NAME = rf"({NAME_WORD}(?:\s+{NAME_WORD}){{0,2}})"
NAME_PATTERNS = [
    re.compile(rf"\b(?i:my name is|name's|this is|it's|it is|i'm|i am)\s+{NAME}"),
    re.compile(rf"\b(?i:mein name ist|ich heiße|ich heisse|ich bin|hier ist)\s+{NAME}"),
    re.compile(rf"^(?:[Hh]i|[Hh]ello|[Hh]allo)?,?\s*{NAME}\s+here\b"),
]
NOT_NAMES = {"Sorry", "Fine", "Good", "Great", "Calling", "Thanks", "Here", "Deutsch", "Monday", "Tuesday",
             "Wednesday", "Thursday", "Friday", "Saturday", "Sunday", "Montag", "Dienstag", "Mittwoch", "Donnerstag",
             "Freitag", "Yes", "No", "Ja", "Nein", "Okay", "Ok", "Then", "Hello", "Hi"}
INTENT_RULES = [
    ("human", r"\b(speak|talk) (to|with) (a |an |the )?(real |actual )?(person|human|someone|somebody|receptionist|"
              r"colleague|staff|manager)|\breal person\b|\b(mit )?(einem )?(menschen|mitarbeiter)\b|\bcall me back\b"),
    ("cancel", r"\bcancel|\babsagen\b|\bstornieren\b"),
    ("reschedule", r"\b(move|reschedule|postpone|change)\b.*\bappointment|\bverschieben\b|\bumbuchen\b"),
    ("book", r"\bbook\b|\bappointment\b|\btermin\b|\bcome in\b|\bsee (a|the) (physio|therapist)\b"),
    ("prices", r"\bcost|\bprice|\bhow much\b|\bkostet\b|\bpreis|\bfee"),
    ("hours", r"\bopen\b|\bopening|\bhours\b|\bclose|\bgeöffnet\b|\böffnungszeit"),
    ("address", r"\bwhere\b.*\b(are you|is the practice|you located|find you|exactly)\b|\baddress\b|\badresse\b|"
                r"\bwo (sind|ist|finde)\b"),
    ("faq", r"\binsurance\b|\binsured\b|\btreat|\bparking\b|\bpark\b|\bbring\b|\bmassage\b|\bprescription\b|"
            r"\bkrankenkasse\b|\brezept\b|\bbehandeln\b|\bparken\b"),
]
AFFIRM = re.compile(r"^(yes|yeah|yep|sure|correct|right|please do|that's right|ja|genau|gerne|richtig)\b",
                    re.IGNORECASE)
DENY = re.compile(r"^(no|nope|nein|don't|do not|lieber nicht)\b", re.IGNORECASE)
GOODBYE = re.compile(r"\b(bye|goodbye|thank you|thanks|tschüss|tschuess|danke|auf wiederhören|that's all|"
                     r"good to know|perfect|great)\b", re.IGNORECASE)
GREETING = re.compile(r"^(hi|hello|hey|good (morning|afternoon)|hallo|guten (tag|morgen))[\s,.!]*$", re.IGNORECASE)
TODAY = date(2027, 1, 11)  # only used to check THAT a phrase contains a day; the agent resolves it itself


def find_name(text: str, expecting_name: bool) -> str | None:
    for pattern in NAME_PATTERNS:
        m = pattern.search(text)
        if m and m.group(1).split()[0] not in NOT_NAMES:
            return m.group(1)
    if expecting_name:
        m = re.fullmatch(rf"\s*(?:(?:[Ii]t's|[Ee]s ist)\s+)?{NAME}[\s.!]*", text)
        if m and m.group(1).split()[0] not in NOT_NAMES:
            return m.group(1)
    return None


def understand(text: str, expecting: str | None) -> dict:
    lower = text.lower()
    intent = next((name for name, pattern in INTENT_RULES if re.search(pattern, lower)), None)
    words = len(re.findall(r"\w+", text))
    if intent is None:
        if words <= 4 and AFFIRM.search(lower.strip()):
            intent = "affirm"
        elif words <= 4 and DENY.search(lower.strip()):
            intent = "deny"
        elif GOODBYE.search(lower) and words <= 8:
            intent = "goodbye"
        elif GREETING.match(lower.strip()):
            intent = "greeting"
    name = find_name(text, expecting == "the caller's name")
    day = text if parse_day(text, TODAY) else None
    at = text if parse_time(text, bare_number=expecting == "a day and time") else None
    if intent is None:
        intent = "inform" if (name or day or at) else "unclear"
    german_hits = len(GERMAN.findall(text))
    return {
        "intent": intent,
        "name": name,
        "day": day,
        "time": at,
        "language": "de" if german_hits >= 1 and not re.search(r"\b(the|and|you|my)\b", lower) else "en",
        "angry": bool(ANGRY.search(text)),
    }


def summarise(facts: dict) -> str:
    name = facts.get("name") or "An unnamed caller"
    outcome = facts.get("outcome")
    appointment = facts.get("appointment") or {}
    when = f"{appointment.get('day')} at {appointment.get('time')}" if appointment else ""
    if outcome == "booked":
        return f"{name} booked an appointment for {when}."
    if outcome == "rescheduled":
        previous = facts.get("previous") or {}
        return f"{name} moved their appointment from {previous.get('day')} at {previous.get('time')} to {when}."
    if outcome == "cancelled":
        return f"{name} cancelled their appointment on {when}."
    if outcome == "handover":
        return f"{name} needs a callback from a colleague (reason: {facts.get('callback_reason')})."
    if outcome == "answered":
        return f"{name} asked about {', '.join(facts.get('topics') or ['the practice'])} and got an answer."
    return f"{name} called; the request was not resolved."


class DemoLLM:
    def complete(self, system: str, user: str) -> str:
        if system.startswith("You are the language understanding step"):
            expecting = re.search(r"just asked for: (.*)\.", user)
            text = user.split("CALLER:", 1)[1].strip()
            return json.dumps(understand(text, expecting.group(1) if expecting else None), ensure_ascii=False)
        if system.startswith("You answer a caller's question"):
            facts = system.split("Facts:\n", 1)[1].strip().splitlines()
            return facts[0].lstrip("- ").strip() if facts and facts[0].strip() else ""
        if system.startswith("Summarise a phone call"):
            return summarise(json.loads(user.split("CALL FACTS:\n", 1)[1]))
        return ""
