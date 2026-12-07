"""Audio handling without speech models: reading WAVs, splitting a call into turns, the transcript fallback,
and text-to-speech when an engine is available."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from voice_agent.pipeline import CALLS_FILE, load_demo_calls
from voice_agent.speech import (
    RATE,
    SpeechError,
    ffmpeg_has_flite,
    read_wav,
    split_turns,
    synthesize,
    transcribe_call,
    tts_backend,
    write_wav,
)

CALLS_DIR = CALLS_FILE.parent


def tone(seconds: float, rate: int = RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * RATE), dtype=np.float32)


def test_split_turns_on_pauses():
    audio = np.concatenate([silence(0.5), tone(1.0), silence(1.2), tone(0.6), silence(0.3), tone(0.4), silence(1)])
    turns = split_turns(audio)
    assert len(turns) == 2  # a 0.3 s pause is not the end of a turn
    assert split_turns(silence(2.0)) == [] and split_turns(np.zeros(10, dtype=np.float32)) == []


def test_wav_round_trip_and_resampling(tmp_path):
    path = write_wav(tmp_path / "a.wav", tone(1.0, 8000), rate=8000)
    audio = read_wav(path)
    assert abs(len(audio) - RATE) < 5 and audio.dtype == np.float32
    assert read_wav(path.read_bytes()).shape == audio.shape
    with pytest.raises(SpeechError):
        read_wav(b"RIFF....not a wav")


@pytest.mark.parametrize("call", load_demo_calls(), ids=lambda c: c["id"])
def test_demo_recordings_split_into_the_transcript_turns(call):
    """The voice-activity detector finds exactly one segment per caller turn in every demo WAV."""
    result = transcribe_call(CALLS_DIR / f"{call['id']}.wav", provider="transcript")
    assert result.method == "transcript" and result.turns == call["turns"]
    assert result.segments == len(call["turns"]) and "segments" not in result.note


def test_transcript_fallback_errors(tmp_path):
    wav = write_wav(tmp_path / "call.wav", np.concatenate([tone(1), silence(1)]))
    with pytest.raises(SpeechError, match="no speech-to-text model"):
        transcribe_call(wav, provider="transcript")
    with pytest.raises(SpeechError, match="not found"):
        transcribe_call(tmp_path / "missing.wav")
    with pytest.raises(SpeechError, match=r"\.wav recording or a \.txt"):
        transcribe_call(CALLS_FILE)


def test_whisper_requested_but_missing(monkeypatch):
    monkeypatch.setattr("voice_agent.speech.whisper_available", lambda: False)
    with pytest.raises(SpeechError, match="faster-whisper is not installed"):
        transcribe_call(CALLS_DIR / "booking_01.wav", provider="whisper")


def test_tts_backend_choice():
    assert tts_backend("none") == "none"
    assert tts_backend("auto") in ("piper", "pyttsx3", "flite", "none")
    with pytest.raises(SpeechError):
        tts_backend("piper", piper_voice="")  # needs a voice file
    assert synthesize("hello", "unused.wav", "none") is None


@pytest.mark.skipif(not (shutil.which("ffmpeg") and ffmpeg_has_flite()), reason="ffmpeg without flite")
def test_flite_speaks_a_reply(tmp_path):
    path = synthesize("Your appointment is on Tuesday at ten.", tmp_path / "reply.wav", "flite")
    audio = read_wav(path)
    assert len(audio) > RATE and len(split_turns(audio)) >= 1
