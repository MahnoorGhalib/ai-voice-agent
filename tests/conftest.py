from __future__ import annotations

import pytest

from voice_agent.agent import Receptionist
from voice_agent.calendar import build_demo_calendar
from voice_agent.config import Settings
from voice_agent.demo import DemoLLM


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(provider="demo", db_path=str(tmp_path / "practice.db"), stt="transcript", tts="none",
                    now="2027-01-11 09:00")


@pytest.fixture
def calendar(settings):
    return build_demo_calendar(settings.db_path, settings.current_time())


@pytest.fixture
def receptionist(settings, calendar) -> Receptionist:
    return Receptionist(DemoLLM(), settings, calendar)


def talk(receptionist: Receptionist, *turns: str):
    """Run a short call; returns (replies, result)."""
    session = receptionist.start_call(source="test")
    replies = [session.handle(turn) for turn in turns]
    return replies, session.finish()
