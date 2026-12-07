"""Turn spoken day and time phrases into a date and an "HH:MM" time, in English and German.

    parse_day("Tuesday", today)              -> the next Tuesday (today counts)
    parse_day("Monday the 18th", today)      -> the 18th (the explicit number wins)
    parse_day("am Freitag", today)           -> the next Friday
    parse_time("10 in the morning")          -> "10:00"
    parse_time("3:30 then")                  -> "15:30"   (1-7 without am/pm = afternoon, as the practice is open)
    parse_time("um neun Uhr")                -> "09:00"

The language model only copies what the caller said; these functions decide what it means, so booking never
depends on how a model formats a date.
"""

from __future__ import annotations

import re
from datetime import date, timedelta

WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    "montag": 0, "dienstag": 1, "mittwoch": 2, "donnerstag": 3, "freitag": 4, "samstag": 5, "sonnabend": 5,
    "sonntag": 6,
}
MONTHS = {
    "january": 1, "januar": 1, "jan": 1, "february": 2, "februar": 2, "feb": 2, "march": 3, "märz": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "mai": 5, "june": 6, "juni": 6, "july": 7, "juli": 7, "august": 8, "aug": 8,
    "september": 9, "sep": 9, "october": 10, "oktober": 10, "oct": 10, "november": 11, "nov": 11,
    "december": 12, "dezember": 12, "dec": 12,
}
NUMBERS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "eins": 1, "ein": 1, "zwei": 2, "drei": 3, "vier": 4, "fünf": 5, "fuenf": 5,
    "sechs": 6, "sieben": 7, "acht": 8, "neun": 9, "zehn": 10, "elf": 11, "zwölf": 12, "zwoelf": 12,
}
_NUM = r"(\d{1,2}|" + "|".join(sorted(NUMBERS, key=len, reverse=True)) + r")"


def _number(token: str) -> int:
    return int(token) if token.isdigit() else NUMBERS[token]


def parse_day(text: str | None, today: date) -> date | None:
    if not text:
        return None
    s = text.lower()
    if re.search(r"\b(today|heute)\b", s):
        return today
    if re.search(r"\b(day after tomorrow|übermorgen|uebermorgen)\b", s):
        return today + timedelta(days=2)
    if re.search(r"\b(tomorrow|morgen)\b", s) and "guten morgen" not in s:
        return today + timedelta(days=1)
    if re.search(r"\b(yesterday|gestern)\b", s):
        return today - timedelta(days=1)
    m = re.search(r"\b(\d{4})-(\d{2})-(\d{2})\b", s)
    if m:
        return date(int(m[1]), int(m[2]), int(m[3]))
    m = re.search(r"\b(\d{1,2})\.(\d{1,2})\.(\d{2,4})?", s)  # 18.01. or 18.01.2027
    if m:
        year = int(m[3]) + (2000 if m[3] and len(m[3]) == 2 else 0) if m[3] else today.year
        return _safe_date(year, int(m[2]), int(m[1]))
    month_names = "|".join(sorted(MONTHS, key=len, reverse=True))
    m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th|\.)?\s+(?:of\s+)?({month_names})\b", s) or re.search(
        rf"\b({month_names})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", s)
    if m:
        day, month = (m[1], m[2]) if m[1].isdigit() else (m[2], m[1])
        year = today.year if (MONTHS[month], int(day)) >= (today.month, today.day) else today.year + 1
        return _safe_date(year, MONTHS[month], int(day))
    m = re.search(r"\b(?:the\s+|den\s+)?(\d{1,2})(st|nd|rd|th|\.)(?=\s|$|[,!?])", s)  # "the 18th", "den 18."
    if m:
        day = int(m[1])
        year, month = today.year, today.month
        if day < today.day:
            year, month = (year + 1, 1) if month == 12 else (year, month + 1)
        return _safe_date(year, month, day)
    for name, weekday in WEEKDAYS.items():
        if re.search(rf"\b{name}s?\b", s):
            if re.search(r"\b(next week|nächste woche|naechste woche)\b", s):
                monday = today + timedelta(days=7 - today.weekday())
                return monday + timedelta(days=weekday)
            return today + timedelta(days=(weekday - today.weekday()) % 7)
    return None


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_time(text: str | None, bare_number: bool = False) -> str | None:
    """"HH:MM" or None. `bare_number=True` also accepts a lone number ("9") as an answer to "what time?"."""
    if not text:
        return None
    s = text.lower().replace("o'clock", "uhr").replace("oclock", "uhr")
    hour = minute = None
    pm = am = False
    m = re.search(r"\b(\d{1,2})[:.](\d{2})\b(?!\.\d)", s)
    if m and not re.search(rf"\b{m[1]}\.{m[2]}\.", s):
        hour, minute = int(m[1]), int(m[2])
    if hour is None:
        m = re.search(rf"\bhalf past {_NUM}\b", s)
        if m:
            hour, minute = _number(m[1]), 30
    if hour is None:
        m = re.search(rf"\bhalb {_NUM}\b", s)  # German "halb zehn" = 9:30
        if m:
            hour, minute = _number(m[1]) - 1, 30
    if hour is None:
        m = (re.search(rf"\b{_NUM}\s*(am|a\.m\.|pm|p\.m\.)", s) or re.search(rf"\b{_NUM}\s*uhr\b", s)
             or re.search(rf"\b(?:at|um|gegen)\s+{_NUM}\b(?!\.\d|\s*(?:st|nd|rd|th)\b)", s))
        if m:
            hour, minute = _number(m[1]), 0
    if hour is None and bare_number:
        # a lone number answering "what time?": "9", "nine please", "9 is fine" (but not "3 days")
        m = re.match(rf"\s*(?:at\s+|um\s+)?{_NUM}\b(?!\s*(?:days?|weeks?|months?|tage|wochen|people|minutes?))", s)
        if m:
            hour, minute = _number(m[1]), 0
    if hour is None:
        return None
    pm = bool(re.search(r"\b(pm|p\.m\.|afternoon|evening|nachmittags?|abends?)\b", s))
    am = bool(re.search(r"\b(am|a\.m\.|morning|morgens|vormittags?)\b", s))
    if pm and hour < 12:
        hour += 12
    elif not am and 1 <= hour <= 7:
        hour += 12  # "3:30" at a practice that opens at 8 means the afternoon
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"
