"""Retrieval over the practice FAQ: the agent answers questions only from these entries.

A small keyword retriever (word overlap with keywords and the English text, weighted by how rare a word is) is
enough for a FAQ of this size, works offline, and is easy to explain. The best entries go to the language model,
which must answer only from them.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

STOP = {"the", "a", "an", "do", "you", "your", "is", "are", "i", "to", "of", "and", "in", "on", "for", "it", "we",
        "can", "what", "how", "my", "me", "be", "at", "with", "there", "this", "that", "from", "last", "ich", "sie",
        "die", "der", "das", "und", "ist", "es", "ein", "eine", "wie", "haben", "kann", "have", "has",
        "any", "if", "one", "please", "our", "us"}
WEAK = {"where", "wo", "when", "wann", "much", "need"}  # question words: count half, the topic word decides
UMLAUTS = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"})


@dataclass
class FaqEntry:
    id: str
    keywords: list[str]
    en: str
    de: str

    def text(self, language: str) -> str:
        return self.de if language == "de" else self.en


def tokens(text: str) -> list[str]:
    words = re.findall(r"[a-z]+", text.lower().translate(UMLAUTS))
    return [w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w  # fridays -> friday
            for w in words if w not in STOP and len(w) > 1]


class FAQ:
    def __init__(self, path: str | Path):
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        self.entries = [FaqEntry(**entry) for entry in raw]
        self._docs = {e.id: set(tokens(" ".join(e.keywords) + " " + e.en)) for e in self.entries}
        n = len(self.entries)
        vocabulary = set().union(*self._docs.values())
        self._idf = {w: math.log(1 + n / sum(w in d for d in self._docs.values())) for w in vocabulary}

    def search(self, question: str, k: int = 2, hint: str | None = None) -> list[tuple[FaqEntry, float]]:
        """Best entries for a question. `hint` (an intent such as "prices") gives its entry a bonus."""
        words = set(tokens(question))
        scored = []
        for entry in self.entries:
            score = sum(self._idf.get(w, 0) * (0.5 if w in WEAK else 1) for w in words & self._docs[entry.id])
            if hint and entry.id == hint:
                score += 2.0
            if score > 0:
                scored.append((entry, round(score, 3)))
        scored.sort(key=lambda pair: (-pair[1], pair[0].id))
        return scored[:k]

    def get(self, entry_id: str) -> FaqEntry | None:
        return next((e for e in self.entries if e.id == entry_id), None)
