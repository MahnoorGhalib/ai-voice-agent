"""Settings from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:  # python-dotenv is optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = REPO_ROOT / "demo_data"
DEMO_NOW = "2027-01-11 09:00"  # the demo calls are written for Monday 11 January 2027, 09:00


def _env(name: str, default: str):
    return field(default_factory=lambda: os.getenv(name, default))


@dataclass
class Settings:
    provider: str = _env("LLM_PROVIDER", "demo")  # demo | gemini | ollama
    gemini_model: str = _env("GEMINI_MODEL", "gemini-2.5-flash")
    ollama_model: str = _env("OLLAMA_MODEL", "llama3.1:8b")
    ollama_url: str = _env("OLLAMA_BASE_URL", "http://localhost:11434")
    db_path: str = _env("DB_PATH", str(DEMO_DIR / "practice.db"))
    faq_path: str = _env("FAQ_PATH", str(DEMO_DIR / "faq.yaml"))
    stt: str = _env("STT_PROVIDER", "auto")  # auto | whisper | transcript
    whisper_model: str = _env("WHISPER_MODEL", "small")
    tts: str = _env("TTS_PROVIDER", "auto")  # auto | piper | pyttsx3 | flite | none
    piper_voice: str = _env("PIPER_VOICE", "")  # path to a piper .onnx voice
    now: str = _env("AGENT_NOW", DEMO_NOW)  # "now" for the demo calendar; set to "real" for the clock
    max_unclear: int = field(default_factory=lambda: int(os.getenv("MAX_UNCLEAR", "2")))

    def current_time(self) -> datetime:
        if self.now.strip().lower() in ("", "real", "now"):
            return datetime.now().replace(second=0, microsecond=0)
        return datetime.strptime(self.now.strip(), "%Y-%m-%d %H:%M")
