"""The three prompts: understand a caller turn, answer from the FAQ, and summarise the call."""

from __future__ import annotations

import json

INTENTS = ["book", "reschedule", "cancel", "hours", "prices", "address", "faq", "human", "greeting", "goodbye",
           "inform", "affirm", "deny", "unclear"]

UNDERSTAND_SYSTEM = """You are the language understanding step of a phone receptionist for a physiotherapy practice.
Read ONE caller turn and reply with ONLY this JSON:
{"intent": "<intent>", "name": <caller's full name or null>, "day": <the day as said, or null>,
 "time": <the time as said, or null>, "language": "en" or "de", "angry": true or false}

Intents:
- book: wants a new appointment          - reschedule: wants to move an appointment
- cancel: wants to cancel an appointment - hours: asks about opening hours
- prices: asks about costs               - address: asks where the practice is
- faq: any other question about the practice (insurance, treatments, parking, what to bring)
- human: wants to talk to a person       - greeting / goodbye (including "thanks, bye")
- inform: only gives details the receptionist asked for (a name, a day, a time)
- affirm: yes / deny: no                 - unclear: you can't tell what the caller wants
Copy names, days and times exactly as said; don't convert them. "language" is the language of THIS turn.
"angry" is true when the caller is upset or complaining."""

FAQ_SYSTEM = """You answer a caller's question for the physiotherapy practice "Lindenhof Physio".
Use ONLY the facts below. If they don't answer the question, say you'll ask a colleague to call back.
Answer in 1 or 2 short spoken sentences, in {language}. No lists, no markdown: this is read out loud.

Facts:
{facts}"""

SUMMARY_SYSTEM = """Summarise a phone call to a physiotherapy practice in ONE short sentence for the staff:
who called, what they wanted, and the result (booked / moved / cancelled / answered / callback needed).
Use only the facts given. English."""


def understand_user(text: str, expecting: str | None, language: str) -> str:
    context = f"The receptionist just asked for: {expecting}.\n" if expecting else ""
    return f"{context}Call language so far: {language}\nCALLER: {text}"


def faq_user(question: str) -> str:
    return f"QUESTION: {question}"


def summary_user(facts: dict) -> str:
    return "CALL FACTS:\n" + json.dumps(facts, ensure_ascii=False, indent=1, default=str)
